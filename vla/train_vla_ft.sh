#!/bin/bash

set -euo pipefail

export COSMOS_ROOT=/mnt/userdir/cosmos-framework

export DATASET_PATH=/mnt/data/RoboFailAtlas_extracted

export EPISODE_LIST_PATH=$COSMOS_ROOT/vla/data_splits/robofailatlas_train.txt

export HF_HOME=/mnt/userdir/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export IMAGINAIRE_OUTPUT_ROOT=/mnt/userdir/outputs

# 保持原始 Nano DCP 路径不变
export COSMOS_DCP_PATH=/mnt/userdir/checkpoints/Cosmos3-Nano-dcp

export WAN_VAE_PATH=/mnt/userdir/hf_cache/hub/models--Wan-AI--Wan2.2-TI2V-5B/snapshots/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/Wan2.2_VAE.pth

export QWEN_TOKENIZER_PATH=/mnt/userdir/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b

export RUN_DIR=$IMAGINAIRE_OUTPUT_ROOT/cosmos3_robofailatlas/forward_dynamics/robofailatlas_fd_nano

cd "$COSMOS_ROOT"

mkdir -p "$IMAGINAIRE_OUTPUT_ROOT/logs"

# ============================================================
# 1. 检查 checkpoint，避免意外从头训练
# ============================================================

if [[ ! -f "$RUN_DIR/checkpoints/latest_checkpoint.txt" ]]; then
    echo "[ERROR] latest_checkpoint.txt not found"
    exit 1
fi

LATEST_CKPT=$(cat "$RUN_DIR/checkpoints/latest_checkpoint.txt")
RESUME_CKPT="$RUN_DIR/checkpoints/$LATEST_CKPT"

echo "============================================================"
echo "Run directory: $RUN_DIR"
echo "Resume checkpoint: $RESUME_CKPT"
echo "============================================================"

# 检查完整训练状态
for component in model optim scheduler trainer; do
    if [[ ! -d "$RESUME_CKPT/$component" ]]; then
        echo "[ERROR] Missing checkpoint component: $component"
        exit 1
    fi
done

# 确认续训起点在10k到20k之间
if [[ ! "$LATEST_CKPT" =~ ^iter_([0-9]+)$ ]]; then
    echo "[ERROR] Invalid checkpoint name: $LATEST_CKPT"
    exit 1
fi

RESUME_ITER=$((10#${BASH_REMATCH[1]}))

if (( RESUME_ITER < 10000 || RESUME_ITER >= 20000 )); then
    echo "[ERROR] Unexpected resume iteration: $RESUME_ITER"
    exit 1
fi

echo "[OK] Checkpoint components found"
echo "[OK] Resume iteration: $RESUME_ITER"

# ============================================================
# 2. 备份原始10k配置
# ============================================================

if [[ "$RESUME_ITER" -eq 10000 && \
      ! -f "$RUN_DIR/config_ft10k.yaml" ]]; then
    cp "$RUN_DIR/config.yaml" "$RUN_DIR/config_ft10k.yaml"
fi

# ============================================================
# 3. Resume Training: 10k -> 20k
# ============================================================

PYTHONPATH=. torchrun \
    --standalone \
    --nproc-per-node=8 \
    -m cosmos_framework.scripts.train \
    --sft-toml vla/configs/robofailatlas_fd_nano.toml \
    -- \
    job.name=robofailatlas_fd_nano \
    trainer.max_iter=20000 \
    'scheduler.cycle_lengths=[10000,10000]' \
    'scheduler.f_max=[1.0,0.5]' \
    'scheduler.f_min=[0.1,0.1]' \
    'scheduler.f_start=[0.1,0.1]' \
    'scheduler.warm_up_steps=[500,500]' \
    dataloader_train.dataloader.batch_size=1 \
    dataloader_train.max_samples_per_batch=1 \
    trainer.grad_accum_iter=2 \
    dataloader_train.dataloader.datasets.robofailatlas.dataset.cfg_dropout_rate=0.1 \
    trainer.straggler_detection.enabled=false \
    checkpoint.save_iter=500 \
    2>&1 | tee "$IMAGINAIRE_OUTPUT_ROOT/logs/robofailatlas_fd_20k_$(date +%Y%m%d_%H%M%S).log"