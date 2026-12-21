import torch

from cosmos_framework.data.generator.action.datasets.robofailatlas_dataset import (
    RoboFailAtlasDataset,
)

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    get_action_robofailatlas_sft_dataset,
)


ROOT = "/mnt/data/RoboFailAtlas_extracted"


print("\n========== RAW DATASET ==========")

dataset = RoboFailAtlasDataset(
    root=ROOT,
    tasks=["blocks_ranking_rgb"],
    chunk_length=16,
    sample_stride=8,
    max_joint_abs=6.283185307,
)

print("Dataset length:", len(dataset))
print("Episode blocks:", len(dataset.get_shuffle_blocks()))

sample = dataset[0]

for key, value in sample.items():

    if isinstance(value, torch.Tensor):
        print(key, value.shape, value.dtype)
    else:
        print(key, value)

assert sample["action"].shape == (16, 14)
assert sample["video"].shape[0] == 3
assert sample["video"].shape[1] == 17
assert sample["video"].dtype == torch.uint8
assert torch.isfinite(sample["action"]).all()

print("\nRaw dataset test passed.")


print("\n========== SFT DATASET ==========")

sft_dataset = get_action_robofailatlas_sft_dataset(
    root=ROOT,
    tasks=["blocks_ranking_rgb"],
    fps=17,
    chunk_length=16,
    sample_stride=8,
    resolution="480",
    max_action_dim=64,
    max_joint_abs=6.283185307,
    tokenizer_config=None,
    cfg_dropout_rate=0.0,
    append_viewpoint_info=False,
    append_duration_fps_timestamps=False,
    append_resolution_info=False,
    format_prompt_as_json=False,
    iterable_shuffle=False,
)

sample = sft_dataset[0]

for key, value in sample.items():

    if isinstance(value, torch.Tensor):
        print(key, value.shape, value.dtype)
    else:
        print(key, type(value).__name__)

assert sample["action"].shape == (16, 64)
assert sample["action_raw"].shape == (16, 14)
assert torch.isfinite(sample["action"]).all()

print("\nSFT dataset test passed.")