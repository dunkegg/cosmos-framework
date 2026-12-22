import os
import json
from pathlib import Path
from collections import Counter

import numpy as np
from tqdm import tqdm


DATASET_ROOT = Path(os.environ["DATASET_PATH"])
EPISODE_LIST = Path(os.environ["EPISODE_LIST_PATH"])

OUTPUT_PATH = Path(
    "vla/data_splits/robofailatlas_interaction_windows.jsonl"
)

CHUNK_LENGTH = 16
NORMAL_STRIDE = 8
INTERACTION_STRIDE = 2

# Initial thresholds
OBJECT_MOTION_THRESHOLD = 0.005
GRIPPER_MOTION_THRESHOLD = 0.005
TCP_LIFT_THRESHOLD = 0.020
OBJECT_LIFT_THRESHOLD = 0.005
GRIPPER_CLOSED_THRESHOLD = 0.002
NEAR_OBJECT_THRESHOLD = 0.08

OBJECT_NAMES = ["block1", "block2", "block3"]
ARM_NAMES = ["left", "right"]

JOINT_IDS = [
    0, 1, 2, 3, 4, 5,
    7, 8, 9, 10, 11, 12,
]


def load_states(path):

    states = []

    with open(path) as f:
        for line in f:
            if line.strip():
                states.append(json.loads(line))

    indices = [s["sample_index"] for s in states]

    if indices != list(range(len(states))):
        raise ValueError("Non-contiguous state indices")

    object_pos = []
    tcp_pos = []
    gripper_qpos = []

    for state in states:

        object_pos.append([
            state["objects"][name]["pose_world"]["position_xyz_m"]
            for name in OBJECT_NAMES
        ])

        tcp_pos.append([
            state["robot"][arm][
                "tcp_pose_world_xyz_quaternion_wxyz"
            ][:3]
            for arm in ARM_NAMES
        ])

        gripper_qpos.append([
            list(
                state["robot"][arm][
                    "gripper_joint_qpos_measured"
                ].values()
            )
            for arm in ARM_NAMES
        ])

    return (
        np.asarray(object_pos, dtype=np.float32),
        np.asarray(tcp_pos, dtype=np.float32),
        np.asarray(gripper_qpos, dtype=np.float32),
    )


def classify_window(obj, tcp, grip):

    # Maximum object displacement from initial frame
    obj_displacement = np.linalg.norm(
        obj - obj[0:1],
        axis=-1,
    )

    object_motion = (
        obj_displacement.max() > OBJECT_MOTION_THRESHOLD
    )

    # Actual gripper joint movement
    gripper_motion = (
        np.ptp(grip, axis=0).max()
        > GRIPPER_MOTION_THRESHOLD
    )

    # Empty lift candidate
    empty_lift = False

    for arm in range(2):

        for k in range(len(tcp) - 1):

            closed = (
                np.abs(grip[k, arm]).max()
                < GRIPPER_CLOSED_THRESHOLD
            )

            if not closed:
                continue

            distances = np.linalg.norm(
                obj[k] - tcp[k, arm],
                axis=-1,
            )

            nearest_obj = np.argmin(distances)

            if distances[nearest_obj] > NEAR_OBJECT_THRESHOLD:
                continue

            tcp_lift = (
                tcp[k:, arm, 2].max()
                - tcp[k, arm, 2]
            )

            object_lift = (
                obj[k:, nearest_obj, 2].max()
                - obj[k, nearest_obj, 2]
            )

            if (
                tcp_lift > TCP_LIFT_THRESHOLD
                and object_lift < OBJECT_LIFT_THRESHOLD
            ):
                empty_lift = True
                break

    tags = []

    if object_motion:
        tags.append("object_motion")

    if gripper_motion:
        tags.append("gripper_motion")

    if empty_lift:
        tags.append("empty_lift_candidate")

    return tags


def main():

    import h5py

    episodes = [
        line.strip()
        for line in EPISODE_LIST.read_text().splitlines()
        if line.strip()
    ]

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    stats = Counter()
    failed = []

    with open(OUTPUT_PATH, "w") as writer:

        for episode in tqdm(episodes):

            ep_dir = DATASET_ROOT / episode

            try:

                obj, tcp, grip = load_states(
                    ep_dir / "diagnostic_states.jsonl"
                )

                actions = np.load(
                    ep_dir / "policy_actions.npy"
                )

                with h5py.File(
                    ep_dir / "data/episode_0000000.hdf5",
                    "r",
                ) as f:
                    num_frames = len(
                        f["vision/cam_head/colors"]
                    )

                max_start = min(
                    len(obj) - CHUNK_LENGTH - 1,
                    num_frames - CHUNK_LENGTH - 1,
                    len(actions) - CHUNK_LENGTH,
                )

                stats["episodes"] += 1

                for start in range(
                    0,
                    max_start + 1,
                    INTERACTION_STRIDE,
                ):

                    end = start + CHUNK_LENGTH

                    action_chunk = actions[start:end]

                    if action_chunk.shape != (16, 14):
                        continue

                    if not np.isfinite(action_chunk).all():
                        continue

                    if (
                        np.abs(
                            action_chunk[:, JOINT_IDS]
                        ).max() > 2 * np.pi
                    ):
                        stats["invalid_action_windows"] += 1
                        continue

                    obj_chunk = obj[start:end + 1]
                    tcp_chunk = tcp[start:end + 1]
                    grip_chunk = grip[start:end + 1]

                    if not all(
                        np.isfinite(x).all()
                        for x in (
                            obj_chunk,
                            tcp_chunk,
                            grip_chunk,
                        )
                    ):
                        stats["invalid_state_windows"] += 1
                        continue

                    tags = classify_window(
                        obj_chunk,
                        tcp_chunk,
                        grip_chunk,
                    )

                    is_interaction = bool(tags)
                    is_original = start % NORMAL_STRIDE == 0

                    if is_original:
                        stats["original_windows"] += 1

                        if is_interaction:
                            stats["original_interaction"] += 1

                    # Normal: stride 8
                    # Interaction: stride 2
                    if not is_interaction and not is_original:
                        continue

                    record = {
                        "episode": episode,
                        "start_frame": start,
                        "end_frame": end,
                        "is_interaction": is_interaction,
                        "is_original_window": is_original,
                        "tags": tags,
                    }

                    writer.write(
                        json.dumps(record) + "\n"
                    )

                    stats["selected_windows"] += 1

                    if is_interaction:
                        stats["selected_interaction"] += 1
                    else:
                        stats["selected_normal"] += 1

                    for tag in tags:
                        stats[tag] += 1

            except Exception as e:

                failed.append({
                    "episode": episode,
                    "error": str(e),
                })

    print("\n===== Statistics =====")

    for key, value in stats.items():
        print(f"{key:30s}: {value}")

    original_ratio = (
        stats["original_interaction"]
        / max(stats["original_windows"], 1)
    )

    selected_ratio = (
        stats["selected_interaction"]
        / max(stats["selected_windows"], 1)
    )

    print(f"\nOriginal interaction ratio: {original_ratio:.2%}")
    print(f"Selected interaction ratio: {selected_ratio:.2%}")

    print(f"\nFailed episodes: {len(failed)}")

    for item in failed[:10]:
        print(item)

    failed_path = OUTPUT_PATH.with_suffix(".failed.json")

    failed_path.write_text(
        json.dumps(failed, indent=2)
    )

    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"Saved: {failed_path}")


if __name__ == "__main__":
    main()
