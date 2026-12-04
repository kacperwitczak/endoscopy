"""Classify annotated pathology versus clean mucosa in Kvasir-Capsule."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

from .paths import SRC4


NORMAL = "normal"
PATHOLOGY = "pathology"
CLASSES = (NORMAL, PATHOLOGY)
NORMAL_LABEL = "Normal clean mucosa"
POSITIVE_LABELS = frozenset({
    "Angiectasia", "Blood - fresh", "Blood - hematin", "Erosion",
    "Erythema", "Lymphangiectasia", "Polyp", "Ulcer",
})
ROLES = ("expert_train", "expert_val", "test")
FOLD_COUNT = 5
DEFAULT_CONFIG = SRC4 / "configs/pathology.yaml"
DEFAULT_MANIFEST = SRC4 / "data/splits_exploratory.csv"


def pathology_splits(rows, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    by_group = defaultdict(list)
    for row in rows:
        if row["domain"] != "capsule" or row["dataset"] != "kvasir_capsule":
            continue
        source = Path(row["image"]).parent.name
        if source == NORMAL_LABEL or source in POSITIVE_LABELS:
            label = NORMAL if source == NORMAL_LABEL else PATHOLOGY
            by_group[row["group_id"]].append(dict(row, anatomy=label, source_label=source))

    by_source = {g: {row["source_label"] for row in records} for g, records in by_group.items()}
    coverage = Counter(label for sources in by_source.values() for label in sources)
    eligible = set(coverage) & POSITIVE_LABELS
    positive_groups = {g for g, sources in by_source.items() if sources & eligible}
    if min(coverage[NORMAL_LABEL], len(positive_groups)) < FOLD_COUNT:
        raise ValueError("Pathology split requires at least five recordings for each binary class")

    # Use label presence per recording so longer recordings cannot determine the split.
    pairs = []
    for group, sources in sorted(by_source.items()):
        if NORMAL_LABEL in sources:
            pairs.append((group, NORMAL))
        if group in positive_groups:
            pairs.append((group, PATHOLOGY))
        pairs.extend((group, label) for label in sorted(sources & eligible) if coverage[label] >= FOLD_COUNT)
    groups, labels = zip(*pairs)
    splitter = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=seed)
    partitions = [{groups[i] for i in indices} for _, indices in splitter.split(labels, labels, groups)]

    def sources(group_ids):
        return {source for group in group_ids for source in by_source[group]}

    candidates = []
    for validation, test in permutations(partitions, 2):
        training = by_group.keys() - validation - test
        train_sources, val_sources, test_sources = map(sources, (training, validation, test))
        if train_sources != set(coverage):
            continue
        if any(NORMAL_LABEL not in labels or not (labels & eligible) for labels in (val_sources, test_sources)):
            continue
        # Decide from annotation coverage only, before any model predictions exist.
        score = (min(len(validation & positive_groups), len(test & positive_groups)),
                 len(test_sources), len(val_sources), len(test & positive_groups))
        candidates.append((score, training, validation, test))
    if not candidates:
        raise ValueError("Could not hold out both classes while retaining all pathology types in training")
    _, *partitions = max(candidates, key=lambda item: item[0])
    return [
        sorted((dict(row, split=role) for group in groups for row in by_group[group]),
               key=lambda row: row["sample_id"])
        for role, groups in zip(ROLES, partitions)
    ]


def split_details(rows):
    counts = Counter(row["source_label"] for row in rows)
    groups = defaultdict(set)
    for row in rows:
        groups[row["source_label"]].add(row["group_id"])
    return {
        "source_counts": dict(sorted(counts.items())),
        "recordings_per_source": {key: len(groups[key]) for key in sorted(groups)},
        "positive_recordings": len({row["group_id"] for row in rows if row["anatomy"] == PATHOLOGY}),
    }


def pathology_metrics(frames):
    from sklearn.metrics import average_precision_score

    counts = Counter(frame["group_id"] for frame in frames)
    matrix = [[0, 0], [0, 0]]
    weighted = [[0.0, 0.0], [0.0, 0.0]]
    truth, probability, weights = [], [], []
    for frame in frames:
        result = frame["scores"]
        actual, predicted = result["truth"], result["predicted"]
        weight = 1 / counts[frame["group_id"]]
        matrix[actual][predicted] += 1
        weighted[actual][predicted] += weight
        truth.append(actual)
        probability.append(result["probabilities"][1])
        weights.append(weight)
    tn, fp = weighted[0]
    fn, tp = weighted[1]
    return {
        "average_precision_pathology": float(average_precision_score(truth, probability, sample_weight=weights)),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "confusion_matrix_frames": matrix,
    }


def main():
    import torch

    from .capsule_pilot import run
    from .fastcut_grid import VARIANTS, completed_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastcut-grid", type=Path, required=True, help="Directory with four trained FastCUT variants")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--translation-batch-size", type=int, default=8)
    args = parser.parse_args()

    checkpoints = {name: completed_checkpoint(args.fastcut_grid / name, 15) for name in VARIANTS}
    torch.set_num_threads(4)
    print(run(args.manifest, checkpoints, args.output, config_path=args.config,
              batch_size=args.translation_batch_size, matched=True,
              checkpoint_methods=dict.fromkeys(checkpoints, "fastcut")), flush=True)


if __name__ == "__main__":
    main()
