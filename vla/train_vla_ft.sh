#!/bin/bash

set -euo pipefail

export COSMOS_ROOT=/mnt/userdir/cosmos-framework

export DATASET_PATH=/mnt/data/RoboFailAtlas_extracted

export EPISODE_LIST_PATH=$COSMOS_ROOT/vla/data_splits/robofailatlas_train.txt

# Enable interaction-aware sampling
export INTERACTION_WINDOWS_PATH=$COSMOS_ROOT/vla/data_splits/robofailatlas_interaction_windows.jsonl

export HF_HOME=/mnt/userdir/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export IMAGINAIRE_OUTPUT_ROOT=/mnt/userdir/outputs

export COSMOS_DCP_PATH=/mnt/userdir/checkpoints/Cosmos3-Nano-dcp

export WAN_VAE_PATH=/mnt/userdir/hf_cache/hub/models--Wan-AI--Wan2.2-TI2V-5B/snapshots/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/Wan2.2_VAE.pth

export QWEN_TOKENIZER_PATH=/mnt/userdir/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b

export RUN_DIR=$IMAGINAIRE_OUTPUT_ROOT/cosmos3_robofailatlas/forward_dynamics/robofailatlas_fd_nano

cd "$COSMOS_ROOT"

mkdir -p "$IMAGINAIRE_OUTPUT_ROOT/logs"

# ============================================================
# 1. Check interaction manifest
# ============================================================

if [[ ! -f "$INTERACTION_WINDOWS_PATH" ]]; then
    echo "[ERROR] Interaction manifest not found"
    exit 1
fi

NUM_WINDOWS=$(wc -l < "$INTERACTION_WINDOWS_PATH")

if [[ "$NUM_WINDOWS" -ne 70489 ]]; then
    echo "[ERROR] Unexpected window count: $NUM_WINDOWS"
    exit 1
fi

echo "[OK] Interaction windows: $NUM_WINDOWS"

# ============================================================
# 2. Check resume checkpoint
# ============================================================

if [[ ! -f "$RUN_DIR/checkpoints/latest_checkpoint.txt" ]]; then
    echo "[ERROR] latest_checkpoint.txt not found"
    exit 1
fi

LATEST_CKPT=$(cat "$RUN_DIR/checkpoints/latest_checkpoint.txt")
RESUME_CKPT="$RUN_DIR/checkpoints/$LATEST_CKPT"

for component in model optim scheduler trainer; do
    if [[ ! -d "$RESUME_CKPT/$component" ]]; then
        echo "[ERROR] Missing checkpoint component: $component"
        exit 1
    fi
done

if [[ ! "$LATEST_CKPT" =~ ^iter_([0-9]+)$ ]]; then
    echo "[ERROR] Invalid checkpoint name: $LATEST_CKPT"
    exit 1
fi

RESUME_ITER=$((10#${BASH_REMATCH[1]}))

if (( RESUME_ITER < 20000 || RESUME_ITER >= 30000 )); then
    echo "[ERROR] Unexpected resume iteration: $RESUME_ITER"
    exit 1
fi

echo "[OK] Resume checkpoint: $RESUME_CKPT"
echo "[OK] Resume iteration: $RESUME_ITER"

# ============================================================
# 3. Save experiment configuration
# ============================================================

if [[ "$RESUME_ITER" -eq 20000 && \
      ! -f "$RUN_DIR/config_ft20k.yaml" ]]; then
    cp "$RUN_DIR/config.yaml" "$RUN_DIR/config_ft20k.yaml"
fi

mkdir -p "$RUN_DIR/interaction_sampling"

cp "$INTERACTION_WINDOWS_PATH" \
    "$RUN_DIR/interaction_sampling/windows.jsonl"

cp "$EPISODE_LIST_PATH" \
    "$RUN_DIR/interaction_sampling/train_episodes.txt"

sha256sum "$INTERACTION_WINDOWS_PATH" \
    > "$RUN_DIR/interaction_sampling/windows.sha256"

# ============================================================
# 4. Resume Training: 20k -> 30k
# ============================================================

PYTHONPATH=. torchrun \
    --standalone \
    --nproc-per-node=8 \
    -m cosmos_framework.scripts.train \
    --sft-toml vla/configs/robofailatlas_fd_nano.toml \
    -- \
    job.name=robofailatlas_fd_nano \
    trainer.max_iter=30000 \
    'scheduler.cycle_lengths=[10000,10000,10000]' \
    'scheduler.f_max=[1.0,0.5,0.5]' \
    'scheduler.f_min=[0.1,0.1,0.1]' \
    'scheduler.f_start=[0.1,0.1,0.1]' \
    'scheduler.warm_up_steps=[500,500,500]' \
    dataloader_train.dataloader.batch_size=1 \
    dataloader_train.max_samples_per_batch=1 \
    trainer.grad_accum_iter=2 \
    dataloader_train.dataloader.datasets.robofailatlas.dataset.cfg_dropout_rate=0.1 \
    trainer.straggler_detection.enabled=false \
    checkpoint.save_iter=500 \
    2>&1 | tee "$IMAGINAIRE_OUTPUT_ROOT/logs/robofailatlas_fd_30k_interaction_$(date +%Y%m%d_%H%M%S).log"