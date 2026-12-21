import gzip
import json
import random
from pathlib import Path
from collections import Counter


# ============================================================
# Configuration
# ============================================================

DATA_ROOT = Path("/mnt/data/RoboFailAtlas")

EXTRACT_ROOT = Path("/mnt/data/RoboFailAtlas_extracted")

SPLIT_ROOT = DATA_ROOT / "annotations/splits"

OUTPUT_ROOT = Path("vla/data_splits")

TASKS = ["blocks_ranking_rgb"]

SPLITS = ["train", "validation", "test"]

SMOKE_EPISODES = 8
OVERFIT_EPISODES = 16

RANDOM_SEED = 42

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# Load official splits
# ============================================================

official = {split: {} for split in SPLITS}

for split in SPLITS:

    path = SPLIT_ROOT / f"{split}.jsonl.gz"

    with gzip.open(path, "rt", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            if record["task"] not in TASKS:
                continue

            episode = record["archive_episode_directory"]

            assert record["split"] == split

            if episode in official[split]:
                raise RuntimeError(
                    f"Duplicate episode: {episode}"
                )

            official[split][episode] = record


# ============================================================
# Check split leakage
# ============================================================

for i, split_a in enumerate(SPLITS):

    for split_b in SPLITS[i + 1:]:

        for field in [
            "archive_episode_directory",
            "scene_group",
            "source_fingerprint",
        ]:

            values_a = {
                r[field]
                for r in official[split_a].values()
                if r.get(field)
            }

            values_b = {
                r[field]
                for r in official[split_b].values()
                if r.get(field)
            }

            overlap = values_a & values_b

            if overlap:
                raise RuntimeError(
                    f"Split leakage: {split_a} / {split_b}, "
                    f"field={field}, count={len(overlap)}, "
                    f"examples={list(overlap)[:5]}"
                )

print("[PASS] No official split overlap detected")


# ============================================================
# Discover local episodes
# ============================================================

local_episodes = set()

for task in TASKS:

    task_root = EXTRACT_ROOT / "RoboTwin" / task

    for manifest_path in task_root.glob("seed_*/manifest.json"):

        episode_root = manifest_path.parent

        required_files = [
            episode_root / "policy_actions.npy",
            episode_root / "data/episode_0000000.hdf5",
        ]

        if not all(p.is_file() for p in required_files):
            print("[INCOMPLETE]", episode_root)
            continue

        episode = episode_root.relative_to(
            EXTRACT_ROOT
        ).as_posix()

        local_episodes.add(episode)


# ============================================================
# Match local episodes to official splits
# ============================================================

matched = {}

all_official_episodes = set()

for split in SPLITS:

    all_official_episodes.update(official[split])

    matched[split] = sorted(
        local_episodes & set(official[split])
    )

unannotated = sorted(
    local_episodes - all_official_episodes
)


# ============================================================
# Save episode lists
# ============================================================

def save_list(name, episodes):

    path = OUTPUT_ROOT / f"robofailatlas_{name}.txt"

    path.write_text(
        "".join(f"{ep}\n" for ep in episodes),
        encoding="utf-8",
    )

    print(f"[SAVED] {path}: {len(episodes)} episodes")


for split in SPLITS:
    save_list(split, matched[split])

save_list("unannotated", unannotated)


# ============================================================
# Smoke / Overfit subsets
# ============================================================

rng = random.Random(RANDOM_SEED)

train_pool = matched["train"].copy()

rng.shuffle(train_pool)

smoke = train_pool[:SMOKE_EPISODES]

overfit = train_pool[:OVERFIT_EPISODES]

save_list("smoke", smoke)

save_list("overfit", overfit)


# ============================================================
# Statistics
# ============================================================

print("\n" + "=" * 70)
print("RoboFailAtlas Split Summary")
print("=" * 70)

print("Tasks:", TASKS)
print("Local complete episodes:", len(local_episodes))

for split in SPLITS:

    outcomes = Counter(
        official[split][ep].get("outcome", "unknown")
        for ep in matched[split]
    )

    print(f"\n[{split.upper()}]")
    print("Official episodes:", len(official[split]))
    print("Local matched episodes:", len(matched[split]))
    print(
        "Not available locally:",
        len(official[split]) - len(matched[split])
    )
    print("Outcomes:", dict(outcomes))

print("\n[UNANNOTATED]")
print("Local episodes:", len(unannotated))

print("\n[SMOKE]")
print("Episodes:", len(smoke))

for ep in smoke:
    print(" ", ep, official["train"][ep]["outcome"])

print("\n[OVERFIT]")
print("Episodes:", len(overfit))

if len(smoke) < SMOKE_EPISODES:
    print("[WARNING] Not enough official training episodes")

if not smoke:
    raise RuntimeError(
        "No local official training episodes available"
    )

assert set(smoke) <= set(matched["train"])
assert set(overfit) <= set(matched["train"])

assert sum(len(v) for v in matched.values()) + len(
    unannotated
) == len(local_episodes)

print("\n[PASS] Local split checks completed")
