#!/bin/bash
set -euo pipefail

cd /mnt/userdir/cosmos-framework

CSV=vla/data_splits/robofailatlas_failure_windows_valid.csv

FT_CKPT=/mnt/userdir/outputs/cosmos3_robofailatlas/forward_dynamics/robofailatlas_fd_nano/checkpoints/iter_000010000

BASE_CKPT=/mnt/userdir/hf_cache/hub/models--nvidia--Cosmos3-Nano/snapshots/e59a53c25979a090fa8706c9acc0c254a6e89b92

tail -n +2 "$CSV" | tr -d '\r' | \
while IFS=, read -r id seed start end code; do

    # 跳过已经完成的 F01
    if [[ "$id" == "F01" ]]; then
        continue
    fi

    echo "========================================"
    echo "Case: $id"
    echo "Seed: $seed"
    echo "Frames: $start - $end"
    echo "Failure: $code"
    echo "========================================"

    SPLIT_NAME="failure_${id}"

    echo "RoboTwin/blocks_ranking_rgb/seed_${seed}" \
        > "vla/data_splits/robofailatlas_${SPLIT_NAME}.txt"

    # Fine-tuned model
    SPLIT="$SPLIT_NAME" \
    MODEL_NAME=ft10k \
    CHECKPOINT="$FT_CKPT" \
    bash vla/run_robofailatlas_fd_eval.sh \
        --experiment action_fd_robofailatlas_posttrain \
        --start-episode 0 \
        --num-episodes 1 \
        --start-frame "$start" \
        --action-mode both

    # Baseline model
    SPLIT="$SPLIT_NAME" \
    MODEL_NAME=baseline \
    CHECKPOINT="$BASE_CKPT" \
    bash vla/run_robofailatlas_fd_eval.sh \
        --start-episode 0 \
        --num-episodes 1 \
        --start-frame "$start" \
        --action-mode both

    # Comparison
    PYTHONPATH=. python3 -m vla.compare_robofailatlas_fd \
        --root outputs/robofailatlas_fd_eval \
        --split "$SPLIT_NAME" \
        --baseline baseline \
        --model ft10k \
        --device cuda:0 \
        --skip-lpips \
        --output-dir \
        "outputs/robofailatlas_fd_eval/comparison/${SPLIT_NAME}"

done

echo "All failure evaluations completed."
