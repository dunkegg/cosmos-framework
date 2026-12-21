set -euo pipefail

export COSMOS_ROOT=/mnt/userdir/cosmos-framework

export DATASET_PATH=/mnt/data/RoboFailAtlas_extracted

export BASE_CHECKPOINT_PATH=/mnt/userdir/checkpoints/Cosmos3-Nano-dcp

export HF_HOME=/mnt/userdir/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export WAN_VAE_PATH=/mnt/userdir/hf_cache/hub/models--Wan-AI--Wan2.2-TI2V-5B/snapshots/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/Wan2.2_VAE.pth

export QWEN_TOKENIZER_PATH=/mnt/userdir/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export NLTK_DATA=/mnt/userdir/nltk_data_local

cd "$COSMOS_ROOT"

RUN_DIR=/mnt/userdir/outputs/cosmos3_robofailatlas/forward_dynamics/robofailatlas_fd_nano

CKPT="$RUN_DIR/checkpoints/$(cat "$RUN_DIR/checkpoints/latest_checkpoint.txt")"

OUTPUT_ROOT=outputs/robofailatlas_fd_eval

SPLIT="${SPLIT:-validation}"

EPISODE_LIST="$COSMOS_ROOT/vla/data_splits/robofailatlas_${SPLIT}.txt"

CHECKPOINT="${CHECKPOINT:-$CKPT}"

MODEL_NAME="${MODEL_NAME:-ft10k}"

export EPISODE_LIST_PATH="$EPISODE_LIST"

export COSMOS_DCP_PATH="$BASE_CHECKPOINT_PATH"

PYTHONPATH=. python3 -m vla.test_robofailatlas_fd \
    --dataset-root "$DATASET_PATH" \
    --episode-list "$EPISODE_LIST" \
    --checkpoint "$CHECKPOINT" \
    --start-episode 0 \
    --num-episodes 4 \
    --start-frame 32 \
    --chunk-length 16 \
    --fps 17 \
    --image-size 480 \
    --num-gpus 8 \
    --master-port 29511 \
    --action-mode real \
    --seed 0 \
    --output-dir "$OUTPUT_ROOT/$MODEL_NAME/$SPLIT" \
    "$@"
