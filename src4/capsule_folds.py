"""Grouped development folds for the capsule classification benchmark."""

from collections import Counter
from dataclasses import dataclass


FOLD_COUNT = 5


@dataclass(frozen=True)
class CapsuleFold:
    number: int
    train: list
    validation: list
    test: list


def summarize_split(rows):
    return {
        "frames": len(rows),
        "groups": sorted({row["group_id"] for row in rows}),
        "class_counts": dict(Counter(row["anatomy"] for row in rows)),
    }


def recording_folds(development, holdout, classes, seed):
    """Assign one test fold and one validation fold to each development recording."""
    from sklearn.model_selection import StratifiedGroupKFold

    rows = sorted(development, key=lambda row: row["sample_id"])
    groups = [row["group_id"] for row in rows]
    if set(groups) & {row["group_id"] for row in holdout}:
        raise ValueError("A recording belongs to both development and the original CE test")
    labels = [row["anatomy"] for row in rows]
    for label in classes:
        if len({group for group, anatomy in zip(groups, labels) if anatomy == label}) < FOLD_COUNT:
            raise ValueError(f"5-fold CV requires at least five development groups for {label}")

    splitter = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=seed)
    partitions = [[rows[index] for index in test] for _, test in splitter.split(labels, labels, groups)]
    for number, partition in enumerate(partitions, start=1):
        if {row["anatomy"] for row in partition} != set(classes):
            raise ValueError(f"Recording fold {number} must contain every configured class")

    folds = []
    for index, test in enumerate(partitions):
        val_index = (index + 1) % FOLD_COUNT
        train = [row for part, partition in enumerate(partitions)
                 if part not in (index, val_index) for row in partition]
        train.sort(key=lambda row: row["sample_id"])
        folds.append(CapsuleFold(index + 1, train, partitions[val_index], test))
    return folds
