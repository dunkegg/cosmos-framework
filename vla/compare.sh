PYTHONPATH=. python3 -m vla.compare_robofailatlas_fd \
    --root outputs/robofailatlas_fd_eval \
    --split validation \
    --baseline baseline_v2 \
    --model ft10k \
    --device cuda:0 \
    --skip-lpips \
    --output-dir outputs/robofailatlas_fd_eval/comparison/baseline_v2_vs_ft10k

# python3 -m vla.compare_robofailatlas_fd \
#     --root /mnt/userdir/cosmos-framework/outputs/robofailatlas_fd_eval \
#     --split overfit \
#     --baseline baseline \
#     --model overfit500 \
#     --skip-lpips