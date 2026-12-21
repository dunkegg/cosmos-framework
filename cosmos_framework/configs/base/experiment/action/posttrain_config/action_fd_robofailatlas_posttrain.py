import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.utils.lazy_config import LazyCall as L

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_fd_droid_posttrain import (
    action_fd_droid_posttrain,
)

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    get_action_robofailatlas_sft_dataset,
)


cs = ConfigStore.instance()

# Reuse the official DROID FD training recipe.
action_fd_robofailatlas_posttrain = copy.deepcopy(
    action_fd_droid_posttrain
)

cfg = action_fd_robofailatlas_posttrain


# ============================================================
# Job
# ============================================================

cfg.job.project = "cosmos3_robofailatlas"

cfg.job.group = "forward_dynamics"

cfg.job.name = (
    "${now:%Y-%m-%d_%H-%M-%S}_robofailatlas_fd_nano"
)

cfg.job.wandb_mode = "disabled"


# ============================================================
# Model
# ============================================================

# 16 actions + 1 initial observation
cfg.model.config.tokenizer.encode_exact_durations = [17]

# Keep the original DROID FD model architecture.
cfg.model.config.sound_gen = False

# 新增：使用本地 Qwen Tokenizer
cfg.model.config.vlm_config.tokenizer.pretrained_model_name = (
    "${oc.env:QWEN_TOKENIZER_PATH}"
)
# ============================================================
# Optimizer
# ============================================================

cfg.optimizer.lr = 1.0e-5

cfg.optimizer.keys_to_select = [
    "moe_gen",
    "time_embedder",
    "vae2llm",
    "llm2vae",
    "action2llm",
    "llm2action",
    "action_modality_embed",
]

cfg.optimizer.lr_multipliers = {
    "action2llm": 5.0,
    "llm2action": 5.0,
    "action_modality_embed": 5.0,
}

cfg.optimizer.weight_decay = 0.05


# ============================================================
# Scheduler
# ============================================================

cfg.scheduler.cycle_lengths = [10000]
cfg.scheduler.f_max = [1.0]
cfg.scheduler.f_min = [0.1]
cfg.scheduler.f_start = [0.1]
cfg.scheduler.warm_up_steps = [100]


# ============================================================
# Trainer
# ============================================================

cfg.trainer.max_iter = 10000
cfg.trainer.grad_accum_iter = 1
cfg.trainer.logging_iter = 10

cfg.trainer.run_validation = False
cfg.trainer.run_validation_on_start = False

cfg.trainer.callbacks.compile_tokenizer.enabled = False

# Disable straggler detection
cfg.trainer.straggler_detection.enabled = False
# ============================================================
# Checkpoint
# ============================================================

cfg.checkpoint.load_path = "${oc.env:COSMOS_DCP_PATH}"

cfg.checkpoint.load_training_state = False
cfg.checkpoint.only_load_scheduler_state = False

cfg.checkpoint.strict_resume = True
cfg.checkpoint.dcp_async_mode_enabled = False

cfg.checkpoint.keys_to_skip_loading = [
    "net_ema.",
]

cfg.checkpoint.save_iter = 500


# ============================================================
# Dataloader
# ============================================================

cfg.dataloader_train.dataset_name = "action_robofailatlas"

cfg.dataloader_train.max_samples_per_batch = 1

loader = cfg.dataloader_train.dataloader

loader.batch_size = 1
loader.num_workers = 1
loader.persistent_workers = True
loader.prefetch_factor = 2

loader.datasets = dict(
    robofailatlas=dict(
        ratio=1,
        dataset=L(get_action_robofailatlas_sft_dataset)(
            root="${oc.env:DATASET_PATH}",

            tasks=["blocks_ranking_rgb"],

            episode_list_path="${oc.env:EPISODE_LIST_PATH}",

            fps=17.0,
            chunk_length=16,
            sample_stride=8,

            camera="cam_head",
            viewpoint="ego_view",
            mode="forward_dynamics",

            resolution="480",

            max_action_dim="${model.config.max_action_dim}",

            max_joint_abs=6.283185307,

            max_episodes=None,

            use_success_only=False,
            action_offset=0,

            tokenizer_config="${model.config.vlm_config.tokenizer}",

            cfg_dropout_rate=0.1,

            append_viewpoint_info=True,
            append_duration_fps_timestamps=True,
            append_resolution_info=True,

            format_prompt_as_json=True,

            iterable_shuffle=True,
            episode_shuffle_seed=42,
        ),
    ),
)

cfg.dataloader_val = None


# ============================================================
# Register experiment
# ============================================================

cs.store(
    group="experiment",
    package="_global_",
    name="action_fd_robofailatlas_posttrain",
    node=action_fd_robofailatlas_posttrain,
)