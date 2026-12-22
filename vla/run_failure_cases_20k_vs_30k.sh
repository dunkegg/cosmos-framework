set -euo pipefail

export COSMOS_ROOT=/mnt/userdir/cosmos-framework

export RUN_DIR=/mnt/userdir/outputs/cosmos3_robofailatlas/forward_dynamics/robofailatlas_fd_nano

cd "$COSMOS_ROOT"

unset INTERACTION_WINDOWS_PATH

OUTPUT_ROOT=outputs/robofailatlas_fd_eval

CKPT_20K="$RUN_DIR/checkpoints/iter_000020000"
CKPT_30K="$RUN_DIR/checkpoints/iter_000030000"

# ============================================================
# Failure cases
# ============================================================

CASES=(
    "F01 1000000027 276"
    "F02 1000000351 192"
    "F03 1000000429 743"
    "F04 1000000655 669"
    "F05 1000000780 135"
    "F06 1000000780 144"
    "F07 1000000941 517"
    "F08 1000000941 524"
    "F09 1000001596 211"
    "F10 1000001596 220"
    "F11 1000001596 383"
    "F12 1000001596 386"
)

# ============================================================
# Check checkpoints
# ============================================================

for ckpt in "$CKPT_20K" "$CKPT_30K"; do
    if [[ ! -d "$ckpt/model" ]]; then
        echo "[ERROR] Checkpoint not found: $ckpt"
        exit 1
    fi
done

# ============================================================
# Run inference
# ============================================================

for item in "${CASES[@]}"; do

    read -r CASE SEED START_FRAME <<< "$item"

    SPLIT_NAME="failure_${CASE}"

    FRAME_PADDED=$(printf "%06d" "$START_FRAME")

    SAMPLE_NAME="blocks_ranking_rgb_seed_${SEED}_frame${FRAME_PADDED}_real"

    EPISODE_LIST="vla/data_splits/robofailatlas_${SPLIT_NAME}.txt"

    EPISODE="RoboTwin/blocks_ranking_rgb/seed_${SEED}"

    # Ensure this episode belongs to validation
    if ! grep -Fxq "$EPISODE" \
        vla/data_splits/robofailatlas_validation.txt; then

        echo "[ERROR] Not a validation episode: $EPISODE"
        exit 1
    fi

    if grep -Fxq "$EPISODE" \
        vla/data_splits/robofailatlas_train.txt; then

        echo "[ERROR] Episode found in training set: $EPISODE"
        exit 1
    fi

    # Create case-specific episode list
    printf "%s\n" "$EPISODE" > "$EPISODE_LIST"

    for MODEL in ft20k ft30k_interaction; do

        if [[ "$MODEL" == "ft20k" ]]; then
            CKPT="$CKPT_20K"
        else
            CKPT="$CKPT_30K"
        fi

        MODEL_OUTPUT="$OUTPUT_ROOT/$MODEL/$SPLIT_NAME"

        echo ""
        echo "========================================"
        echo "Case:       $CASE"
        echo "Model:      $MODEL"
        echo "Seed:       $SEED"
        echo "Start:      $START_FRAME"
        echo "Checkpoint: $CKPT"
        echo "========================================"

        # Reuse existing prediction video if available.
        EXISTING=""

        if [[ -d "$MODEL_OUTPUT" ]]; then
            EXISTING=$(find "$MODEL_OUTPUT" \
                -type f \
                -name "${SAMPLE_NAME}.mp4" \
                -size +0c \
                -print -quit)
        fi

        if [[ -n "$EXISTING" ]] && \
            ffprobe -v error \
                -select_streams v:0 \
                -show_entries stream=codec_name \
                "$EXISTING" >/dev/null 2>&1; then

            echo "[SKIP] Existing prediction: $EXISTING"
            continue
        fi

        SPLIT="$SPLIT_NAME" \
        MODEL_NAME="$MODEL" \
        CHECKPOINT="$CKPT" \
        bash vla/run_robofailatlas_fd_eval.sh \
            --experiment action_fd_robofailatlas_posttrain \
            --start-episode 0 \
            --num-episodes 1 \
            --start-frame "$START_FRAME" \
            --action-mode real \
            --seed 0

    done

done

echo ""
echo "[OK] All inference jobs completed"
