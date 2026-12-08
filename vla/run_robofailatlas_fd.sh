#!/usr/bin/env bash
source .env
set -euo pipefail

export COSMOS_ROOT=/mnt/userdir/cosmos-framework

# Cosmos3-Nano 权重路径，替换为实际路径
# export CHECKPOINT_PATH=/mnt/userdir/hf_cache/hub/models--nvidia--Cosmos3-Nano/snapshots/e59a53c25979a090fa8706c9acc0c254a6e89b92
export CHECKPOINT_PATH=/mnt/userdir/hf_cache/hub/models--nvidia--Cosmos3-Super/snapshots/f543c56225b2e04d0ad141e29655be3a45d9c455


# RoboFailAtlas 单条 Episode 路径
export EP_ROOT=/mnt/data/RoboFailAtlas/data/RoboTwin/adjust_bottle/RoboTwin/adjust_bottle/seed_00100046


# GPU 数量
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

cd "$COSMOS_ROOT"



# ========================================
# 1. Environment
# ========================================


export COSMOS_ROOT="${COSMOS_ROOT:-/mnt/userdir/cosmos-framework}"
export OUTPUT_DIR="${OUTPUT_DIR:-${COSMOS_ROOT}/outputs/robofailatlas_fd_test}"

export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export START_FRAME="${START_FRAME:-30}"
export ACTION_CHUNK_SIZE="${ACTION_CHUNK_SIZE:-16}"
export FPS="${FPS:-17}"
export IMAGE_SIZE="${IMAGE_SIZE:-480}"
export CAMERA="${CAMERA:-cam_head}"
export VIEW_POINT="${VIEW_POINT:-ego_view}"
export SEED="${SEED:-0}"

export DOMAIN_NAME="robotwin"
export ACTION_DIM=14

cd "$COSMOS_ROOT"

export EP_ROOT="$(realpath "$EP_ROOT")"
export OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"
export CHECKPOINT_PATH="$(realpath "$CHECKPOINT_PATH")"

export INPUT_DIR="$OUTPUT_DIR/prepared_inputs"

mkdir -p "$INPUT_DIR"

echo "========================================"
echo "RoboFailAtlas Forward Dynamics Test"
echo "========================================"
echo "Checkpoint:   $CHECKPOINT_PATH"
echo "Episode:      $EP_ROOT"
echo "Output:       $OUTPUT_DIR"
echo "Start frame:  $START_FRAME"
echo "Action chunk: $ACTION_CHUNK_SIZE"
echo "FPS:          $FPS"
echo "Camera:       $CAMERA"
echo "Domain:       $DOMAIN_NAME"
echo "Action dim:   $ACTION_DIM"
echo "GPU count:    $NPROC_PER_NODE"
echo "========================================"

# ========================================
# 2. Prepare image, actions and config
# ========================================

python - <<'PY'

import os
import io
import json
import h5py
import numpy as np

from PIL import Image
from pathlib import Path

root = Path(os.environ["EP_ROOT"])
out = Path(os.environ["INPUT_DIR"])

start = int(os.environ["START_FRAME"])
chunk_size = int(os.environ["ACTION_CHUNK_SIZE"])
fps = int(os.environ["FPS"])
image_size = int(os.environ["IMAGE_SIZE"])
camera = os.environ["CAMERA"]
seed = int(os.environ["SEED"])
domain = os.environ["DOMAIN_NAME"]
action_dim = int(os.environ["ACTION_DIM"])
viewpoint = os.environ["VIEW_POINT"]

end = start + chunk_size

h5_path = root / "data/episode_0000000.hdf5"
action_path = root / "policy_actions.npy"
manifest_path = root / "manifest.json"
diagnostic_path = root / "diagnostic_states.jsonl"

# ========================================
# Load manifest
# ========================================

with open(manifest_path) as f:
    manifest = json.load(f)

instruction = manifest["instruction"]
action_period = manifest["policy_action_period_s"]

assert manifest["action_type"] == "joint"

print("\nInstruction:", instruction)
print("Action period:", action_period)
print("Prediction horizon:", chunk_size * action_period)

# ========================================
# Load real policy actions
# ========================================

all_actions = np.load(
    action_path,
    allow_pickle=False
).astype(np.float32)

assert all_actions.ndim == 2
assert all_actions.shape[1] == action_dim
assert 0 <= start < end <= len(all_actions)

real_actions = all_actions[start:end].copy()

assert real_actions.shape == (chunk_size, action_dim)
assert np.isfinite(real_actions).all()

# ========================================
# Load ground-truth images
# ========================================

frames = []

with h5py.File(h5_path, "r") as f:

    images = f[f"vision/{camera}/colors"]

    assert end < len(images), (
        f"Requested end frame {end}, "
        f"but HDF5 contains only {len(images)} frames"
    )

    for idx in range(start, end + 1):

        img = Image.open(
            io.BytesIO(bytes(images[idx]))
        ).convert("RGB")

        frames.append(img)

# Save initial observation

initial_image = out / "condition.png"
frames[0].save(initial_image)

# Save ground-truth frames

gt_dir = out / "gt_frames"
gt_dir.mkdir(exist_ok=True)

for idx, img in enumerate(frames):
    img.save(gt_dir / f"{start + idx:06d}.png")

# Save ground-truth GIF at actual control frequency

frames[0].save(
    out / "ground_truth.gif",
    save_all=True,
    append_images=frames[1:],
    duration=round(action_period * 1000),
    loop=0,
)

print("Condition image:", initial_image)
print("Image size:", frames[0].size)
print("GT frame count:", len(frames))

# ========================================
# Construct static action baseline
# ========================================

with open(diagnostic_path) as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

record = next(
    r for r in records
    if r["raw_state_index"] == start
)

left = record["robot"]["left"]
right = record["robot"]["right"]

# [Left joint(6), Left gripper(1),
#  Right joint(6), Right gripper(1)]

current_qpos = np.asarray(
    left["arm_joint_qpos_measured"]
    + [left["gripper_command_normalized"]]
    + right["arm_joint_qpos_measured"]
    + [right["gripper_command_normalized"]],
    dtype=np.float32
)

assert current_qpos.shape == (action_dim,)

static_actions = np.repeat(
    current_qpos[None, :],
    chunk_size,
    axis=0
)

assert static_actions.shape == real_actions.shape
assert np.isfinite(static_actions).all()

# ========================================
# Save action JSON
# ========================================

real_path = out / "real_actions.json"
static_path = out / "static_actions.json"

real_path.write_text(
    json.dumps(real_actions.tolist())
)

static_path.write_text(
    json.dumps(static_actions.tolist())
)

print("\nReal action shape:", real_actions.shape)
print("Static action shape:", static_actions.shape)

print("\nReal action first row:")
print(real_actions[0])

print("\nReal action last row:")
print(real_actions[-1])

print("\nStatic action:")
print(current_qpos)

print("\nMean absolute action difference:")
print(np.abs(real_actions - static_actions).mean(axis=0))

# ========================================
# Build Cosmos3 inference config
# ========================================

common = {
    "model_mode": "forward_dynamics",
    "domain_name": domain,
    "action_chunk_size": chunk_size,
    "fps": fps,
    "image_size": image_size,
    "view_point": viewpoint,
    "prompt": instruction,
    "seed": seed,
    "vision_path": str(initial_image),
}

samples = [
    {
        **common,
        "name": "real_action",
        "action_path": str(real_path),
    },
    {
        **common,
        "name": "static_action",
        "action_path": str(static_path),
    },
]

config_path = out / "inference_batch.jsonl"

with config_path.open("w") as f:

    for sample in samples:
        f.write(json.dumps(sample) + "\n")

# ========================================
# Save experiment metadata
# ========================================

metadata = {
    "episode": str(root),
    "instruction": instruction,
    "camera": camera,
    "start_frame": start,
    "end_frame": end,
    "action_chunk_size": chunk_size,
    "action_dim": action_dim,
    "actual_action_period_s": action_period,
    "actual_fps": 1.0 / action_period,
    "conditioning_fps": fps,
    "prediction_horizon_s": chunk_size * action_period,
    "domain_name": domain,
    "domain_id": 17,
    "episode_status": manifest.get("episode_status"),
}

(out / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nInference config:")
print(config_path.read_text())

print("\nData preparation completed.")

PY

# ========================================
# 3. Run Cosmos3 Forward Dynamics
# ========================================

echo "========================================"
echo "Starting Cosmos3 inference"
echo "========================================"

torchrun \
    --standalone \
    --nproc-per-node="$NPROC_PER_NODE" \
    -m cosmos_framework.scripts.inference \
    --parallelism-preset=throughput \
    -i "$INPUT_DIR/inference_batch.jsonl" \
    -o "$OUTPUT_DIR/predictions" \
    --checkpoint-path "$CHECKPOINT_PATH" \
    2>&1 | tee "$OUTPUT_DIR/inference.log"

echo "========================================"
echo "Inference completed"
echo "Results: $OUTPUT_DIR"
echo "========================================"