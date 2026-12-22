from __future__ import annotations

import os
from collections import defaultdict
import io
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.utils.domain_utils import (
    get_domain_id,
)


class RoboFailAtlasDataset(Dataset):

    JOINT_IDS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]

    def __init__(
        self,
        root: str,
        tasks: list[str] | tuple[str, ...] = ("blocks_ranking_rgb",),
        episode_list_path: str | None = None,
        fps: float = 17.0,
        chunk_length: int = 16,
        sample_stride: int = 8,
        camera: str = "cam_head",
        viewpoint: str = "ego_view",
        mode: str = "forward_dynamics",
        max_joint_abs: float | None = 6.283185307,
        max_episodes: int | None = None,
        use_success_only: bool = False,
        action_offset: int = 0,
        interaction_windows_path: str | None = None,
    ):
        super().__init__()

        self._root = Path(root)
        self._fps = fps
        self._chunk_length = chunk_length
        self._sample_stride = sample_stride
        self._camera = camera
        self._viewpoint = viewpoint
        self._mode = mode
        self._action_offset = action_offset

        self._domain_name = "robotwin"
        self._domain_id = get_domain_id(self._domain_name)

        self._episodes = []
        self._samples = []
        self._shuffle_blocks = []

        self._excluded_windows = 0

        if mode != "forward_dynamics":
            raise ValueError("Only forward_dynamics is supported")

        if chunk_length < 1 or sample_stride < 1:
            raise ValueError("Invalid chunk length or stride")

        if action_offset < 0:
            raise ValueError("Negative action_offset is unsupported")

        allowed_episodes = None

        if episode_list_path is not None:
            allowed_episodes = {
                line.strip()
                for line in Path(episode_list_path).read_text().splitlines()
                if line.strip()
            }

        # ============================================================
        # Interaction-aware sampling
        # ============================================================

        interaction_windows_path = (
            interaction_windows_path
            or os.environ.get("INTERACTION_WINDOWS_PATH")
        )

        interaction_windows = None

        if interaction_windows_path:

            if chunk_length != 16:
                raise ValueError(
                    "Interaction manifest requires chunk_length=16"
                )

            if action_offset != 0:
                raise ValueError(
                    "Interaction manifest requires action_offset=0"
                )

            if camera != "cam_head":
                raise ValueError(
                    "Interaction manifest requires camera=cam_head"
                )

            if sample_stride != 8:
                raise ValueError(
                    "Interaction manifest requires sample_stride=8"
                )

            if allowed_episodes is None:
                raise ValueError(
                    "episode_list_path is required for interaction sampling"
                )

            interaction_windows = defaultdict(set)

            manifest_path = Path(interaction_windows_path)

            with manifest_path.open("r") as f:

                for line in f:

                    if not line.strip():
                        continue

                    record = json.loads(line)

                    episode_key = record["episode"]

                    # Only use episodes belonging to the current split
                    if episode_key not in allowed_episodes:
                        continue

                    start = int(record["start_frame"])
                    end = int(record["end_frame"])

                    if start < 0 or end - start != chunk_length:
                        raise ValueError(
                            f"Invalid interaction window: {record}"
                        )

                    interaction_windows[episode_key].add(start)

            interaction_windows = {
                key: sorted(starts)
                for key, starts in interaction_windows.items()
            }

            missing = allowed_episodes - set(interaction_windows)

            if missing:
                raise RuntimeError(
                    f"{len(missing)} episodes missing from "
                    f"interaction manifest: {sorted(missing)[:5]}"
                )

            print(
                "[RoboFailAtlas] Interaction-aware sampling enabled: "
                f"episodes={len(interaction_windows)}, "
                f"windows={sum(map(len, interaction_windows.values()))}"
            )

        else:

            print(
                "[RoboFailAtlas] Uniform sampling enabled: "
                f"stride={sample_stride}"
            )




        for task in tasks:

            task_root = self._root / "RoboTwin" / task

            for manifest_path in sorted(
                task_root.glob("seed_*/manifest.json")
            ):

                if (
                    max_episodes is not None
                    and len(self._episodes) >= max_episodes
                ):
                    break

                episode_root = manifest_path.parent

                episode_key = str(
                    episode_root.relative_to(self._root)
                )

                if (
                    allowed_episodes is not None
                    and episode_key not in allowed_episodes
                ):
                    continue

                manifest = json.loads(
                    manifest_path.read_text()
                )

                if manifest.get("action_type") != "joint":
                    continue

                if (
                    use_success_only
                    and not manifest.get("policy_success", False)
                ):
                    continue

                period = float(
                    manifest["policy_action_period_s"]
                )

                if not np.isclose(period, 0.06):
                    raise ValueError(
                        f"Unexpected action period: "
                        f"{episode_root}: {period}"
                    )

                action_path = (
                    episode_root / "policy_actions.npy"
                )

                h5_path = (
                    episode_root
                    / "data"
                    / "episode_0000000.hdf5"
                )

                if not action_path.exists() or not h5_path.exists():
                    continue

                actions = np.load(
                    action_path,
                    allow_pickle=False,
                ).astype(np.float32)

                if actions.ndim != 2 or actions.shape[1] != 14:
                    raise ValueError(
                        f"Invalid actions: {actions.shape}"
                    )

                with h5py.File(h5_path, "r") as f:
                    num_frames = len(
                        f[f"vision/{camera}/colors"]
                    )

                num_actions = len(actions)

                # HDF5 RGB does not include terminal RGB.
                max_start = min(
                    num_frames - chunk_length - 1,
                    num_actions - chunk_length - action_offset,
                )

                if max_start < 0:
                    continue

                bad_frames = ~np.isfinite(actions).all(axis=1)

                if max_joint_abs is not None:
                    bad_frames |= np.any(
                        np.abs(actions[:, self.JOINT_IDS])
                        > max_joint_abs,
                        axis=1,
                    )

                valid_starts = []

                if interaction_windows is not None:

                    candidate_starts = interaction_windows.get(
                        episode_key, []
                    )

                else:

                    candidate_starts = range(
                        0,
                        max_start + 1,
                        sample_stride,
                    )

                for start in candidate_starts:

                    # Check video/action boundaries
                    if start < 0 or start > max_start:

                        self._excluded_windows += 1
                        continue

                    action_start = start + action_offset
                    action_end = action_start + chunk_length

                    # Keep original action validity checks
                    if bad_frames[action_start:action_end].any():

                        self._excluded_windows += 1
                        continue

                    valid_starts.append(start)

                if not valid_starts:
                    continue

                episode_idx = len(self._episodes)

                self._episodes.append({
                    "episode_key": episode_key,
                    "root": episode_root,
                    "h5_path": h5_path,
                    "actions": actions,
                    "instruction": manifest["instruction"],
                    "success": manifest.get("policy_success"),
                })

                block_start = len(self._samples)

                self._samples.extend(
                    (episode_idx, start)
                    for start in valid_starts
                )

                self._shuffle_blocks.append(
                    (block_start, len(valid_starts))
                )

        print(
            "[RoboFailAtlas] "
            f"episodes={len(self._episodes)}, "
            f"samples={len(self._samples)}, "
            f"excluded_windows={self._excluded_windows}"
        )

        if not self._samples:
            raise RuntimeError(
                "No valid RoboFailAtlas training samples"
            )

    @property
    def action_dim(self):
        return 14

    @property
    def fps(self):
        return self._fps

    @property
    def chunk_length(self):
        return self._chunk_length

    @property
    def domain_id(self):
        return self._domain_id

    def __len__(self):
        return len(self._samples)

    def get_shuffle_blocks(self):
        return self._shuffle_blocks

    def _load_video(
        self,
        h5_path: Path,
        start: int,
    ) -> torch.Tensor:

        end = start + self._chunk_length + 1

        frames = []

        with h5py.File(h5_path, "r") as f:

            colors = f[
                f"vision/{self._camera}/colors"
            ]

            for i in range(start, end):

                image = Image.open(
                    io.BytesIO(bytes(colors[i]))
                ).convert("RGB")

                frames.append(
                    np.asarray(image).copy()
                )

        # [T, H, W, C]
        video = np.stack(frames, axis=0)

        # [C, T, H, W], uint8
        video = torch.from_numpy(video).permute(
            3, 0, 1, 2
        ).contiguous()

        return video

    def __getitem__(
        self,
        idx: int,
    ) -> dict[str, Any]:

        episode_idx, start = self._samples[idx]

        episode = self._episodes[episode_idx]

        action_start = start + self._action_offset
        action_end = action_start + self._chunk_length

        action = torch.from_numpy(
            episode["actions"][
                action_start:action_end
            ].copy()
        ).float()

        video = self._load_video(
            episode["h5_path"],
            start,
        )

        return {
            "video": video,
            "action": action,
            "ai_caption": episode["instruction"],
            "conditioning_fps": torch.tensor(
                self._fps,
                dtype=torch.long,
            ),
            "mode": self._mode,
            "domain_id": torch.tensor(
                self._domain_id,
                dtype=torch.long,
            ),
            "viewpoint": self._viewpoint,
            "video_num_frames": self._chunk_length + 1,
        }