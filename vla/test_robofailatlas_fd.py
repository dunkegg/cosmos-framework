import argparse
import io
import json
import os
import subprocess
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image


JOINT_IDS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def load_episode_list(root, episode_list):

    with open(episode_list, "r") as f:
        paths = [
            line.strip()
            for line in f
            if line.strip()
        ]

    episodes = []

    for path in paths:
        ep_dir = Path(path)

        if not ep_dir.is_absolute():
            ep_dir = root / ep_dir

        if not (ep_dir / "manifest.json").exists():
            print(f"[skip] Missing manifest: {ep_dir}")
            continue

        episodes.append(ep_dir)

    return episodes


def decode_image(value):

    if isinstance(value, np.ndarray):
        if value.ndim == 3:
            return Image.fromarray(value).convert("RGB")

        value = value.tobytes()

    return Image.open(io.BytesIO(value)).convert("RGB")


def load_frames(h5_path, camera, start, num_frames):

    frames = []

    with h5py.File(h5_path, "r") as f:

        colors = f[f"vision/{camera}/colors"]

        if start + num_frames > len(colors):
            raise ValueError(
                f"Not enough video frames: "
                f"start={start}, "
                f"required={num_frames}, "
                f"available={len(colors)}"
            )

        for i in range(start, start + num_frames):

            image = Image.open(
                io.BytesIO(bytes(colors[i]))
            ).convert("RGB")

            frames.append(image)

    return frames


def save_video(frames, output_path, fps):

    w, h = frames[0].size

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Cannot create video: {output_path}"
        )

    try:
        for frame in frames:
            rgb = np.asarray(frame.convert("RGB"))

            bgr = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR,
            )

            writer.write(bgr)

    finally:
        writer.release()


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


def valid_actions(actions, chunk_length):

    if actions.shape != (chunk_length, 14):
        return False

    if not np.isfinite(actions).all():
        return False

    if np.abs(actions[:, JOINT_IDS]).max() > 2 * np.pi:
        return False

    return True


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        required=True,
    )

    parser.add_argument(
        "--episode-list",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--start-episode",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--num-episodes",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--chunk-length",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=17,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=480,
    )

    parser.add_argument(
        "--camera",
        default="cam_head",
    )

    parser.add_argument(
        "--num-gpus",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--master-port",
        type=int,
        default=29511,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--action-mode",
        choices=["real", "constant", "both"],
        default="real",
    )

    parser.add_argument(
        "--config-file",
        default=None,
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
    )
    args = parser.parse_args()

    root = Path(args.dataset_root).resolve()
    output_root = Path(args.output_dir).resolve()

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    episodes = load_episode_list(
        root,
        args.episode_list,
    )

    episodes = episodes[
        args.start_episode:
        args.start_episode + args.num_episodes
    ]

    samples = []

    for ep_dir in episodes:

        print(f"\n[episode] {ep_dir}")

        manifest_path = ep_dir / "manifest.json"
        action_file = ep_dir / "policy_actions.npy"

        h5_path = (
            ep_dir
            / "data"
            / "episode_0000000.hdf5"
        )

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        actions = np.load(action_file).astype(
            np.float32
        )

        start = args.start_frame
        end = start + args.chunk_length

        real_actions = actions[start:end]

        if not valid_actions(
            real_actions,
            args.chunk_length,
        ):
            print("[skip] Invalid action window")
            continue

        frames = load_frames(
            h5_path=h5_path,
            camera=args.camera,
            start=start,
            num_frames=args.chunk_length + 1,
        )

        task = ep_dir.parent.name
        episode_name = ep_dir.name

        sample_name = (
            f"{task}_{episode_name}_frame{start:06d}"
        )

        sample_dir = output_root / sample_name

        sample_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Initial observation only
        condition_path = sample_dir / "condition.png"

        frames[0].save(condition_path)

        # Ground truth video
        gt_path = sample_dir / "ground_truth.mp4"

        save_video(
            frames,
            gt_path,
            args.fps,
        )

        prompt = manifest.get("instruction")

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Missing instruction: {manifest_path}"
            )

        action_sets = {}

        if args.action_mode in ["real", "both"]:
            action_sets["real"] = real_actions

        if args.action_mode in ["constant", "both"]:

            # Repeat the first requested joint setpoint.
            # This is a constant-action test, not necessarily
            # an exact stationary-state test.
            constant_actions = np.repeat(
                real_actions[:1],
                args.chunk_length,
                axis=0,
            )

            action_sets["constant"] = constant_actions

        for action_name, action in action_sets.items():

            action_path = (
                sample_dir
                / f"action_{action_name}.json"
            )

            save_json(
                action_path,
                action.tolist(),
            )

            sample = {
                "action_chunk_size": args.chunk_length,
                "action_path": str(action_path),
                "domain_name": "robotwin",
                "fps": args.fps,
                "image_size": args.image_size,
                "view_point": "ego_view",
                "model_mode": "forward_dynamics",
                "name": f"{sample_name}_{action_name}",
                "prompt": prompt,
                "seed": args.seed,
                "vision_path": str(condition_path),
            }

            samples.append(sample)

            print(
                f"[action] {action_name} "
                f"shape={action.shape}"
            )

        save_json(
            sample_dir / "metadata.json",
            {
                "episode": str(ep_dir),
                "start_frame": start,
                "end_frame": end,
                "fps": args.fps,
                "instruction": prompt,
                "policy_success": manifest.get(
                    "policy_success"
                ),
                "checkpoint": args.checkpoint,
            },
        )

        print(f"[condition] {condition_path}")
        print(f"[ground truth] {gt_path}")

    if not samples:
        raise RuntimeError("No valid samples prepared")

    jsonl_path = output_root / "samples.jsonl"

    with open(jsonl_path, "w", encoding="utf-8") as f:

        for sample in samples:

            f.write(
                json.dumps(
                    sample,
                    ensure_ascii=False,
                ) + "\n"
            )

    print(f"\n[batch] {jsonl_path}")
    print(f"[samples] {len(samples)}")

    if args.prepare_only:
        print("[done] prepare-only")
        return

    prediction_dir = output_root / "prediction"

    prediction_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cmd = [
        "torchrun",
        f"--nproc-per-node={args.num_gpus}",
        f"--master-port={args.master_port}",
        "-m",
        "cosmos_framework.scripts.inference",
        "--parallelism-preset=throughput",
        "-i",
        str(jsonl_path),
        "-o",
        str(prediction_dir),
        "--checkpoint-path",
        str(Path(args.checkpoint).resolve()),
        f"--seed={args.seed}",
    ]

    if args.config_file is not None:

        cmd.extend([
            "--config-file",
            str(Path(args.config_file).resolve()),
        ])
    if args.experiment is not None:

        cmd.extend([
            "--experiment",
            args.experiment,
        ])
    print("\n[run]")
    print(" ".join(cmd))

    subprocess.run(
        cmd,
        env=os.environ.copy(),
        check=True,
    )

    print(f"[done] {prediction_dir}")


if __name__ == "__main__":
    main()