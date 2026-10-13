"""Deterministic domain/class sampling and stateless reconstruction batch order."""

import random

from src.data.splits import validate_splits


def choose_class_samples(splits, split, per_class, seed):
    """Fixed class-stratified diagnostic sample from train/validation only."""
    if split not in ("train", "validation"):
        raise ValueError(
            "Reconstruction diagnostics may sample train or validation, not test"
        )
    if isinstance(per_class, bool) or not isinstance(per_class, int) or per_class < 1:
        raise ValueError("per_class must be a positive integer")
    validate_splits(splits)
    groups = {}
    for row in splits[split]:
        if row["domain"] in ("CE", "ENDO") and not row.get("error"):
            label = row.get("label")
            if label is not None and not isinstance(label, str):
                raise ValueError("Expected a single class label per image")
            groups.setdefault((row["domain"], label or "(unlabelled)"), []).append(row)
    if {domain for domain, _ in groups} != {"CE", "ENDO"}:
        raise ValueError("Both CE and ENDO must be available in the selected split")
    selected, counts = [], []
    for (domain, label), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["path"])
        count = min(per_class, len(rows))
        selected.extend(
            random.Random(f"{seed}:{split}:{domain}:{label}").sample(rows, count)
        )
        counts.append(
            {
                "domain": domain,
                "label": label,
                "available": len(rows),
                "selected": count,
            }
        )
    return selected, counts
