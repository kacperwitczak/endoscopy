"""Rebuild development splits from the Capsule Vision 2024 image release."""

import random
import re
from collections import Counter, defaultdict

from .capsule_external_data import canonical_label
from .inference import IMAGE_SUFFIXES
from .paths import sha256


def cv2024_development(root, test, seed, *, validation_groups, cap_normal=False):
    root = root.resolve()
    if not all((root / split).is_dir() for split in ("training", "validation")):
        raise ValueError(f"Expected extracted Capsule Vision training/ and validation/ at {root}")
    test_hashes = {sha256(row["image"]) for row in test}
    by_content = defaultdict(list)
    removed = Counter()
    for path in sorted(root.glob("*/*/*/*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        original_split, folder, source, _ = path.relative_to(root).parts
        if original_split not in ("training", "validation"):
            continue
        label = canonical_label(folder)
        if label is None or source not in ("KVASIR", "SEE-AI", "KID", "AIIMS"):
            raise ValueError(f"Unrecognized Capsule Vision image path: {path}")
        if source == "AIIMS":
            removed["aiims_training_source"] += 1
            continue
        if source == "KVASIR":
            match = re.fullmatch(r"([0-9a-f]{16})_\d+", path.stem, re.IGNORECASE)
            if match is None:
                raise ValueError(f"Missing Kvasir recording ID: {path.name}")
            group = f"capsule/video/{match.group(1).lower()}"
        else:
            group = f"cv2024/source/{source}"
        digest = sha256(path)
        if digest in test_hashes:
            removed["identical_to_aiims_test"] += 1
            continue
        by_content[digest].append({
            "sample_id": "cv2024/" + path.relative_to(root).as_posix(), "group_id": group,
            "dataset": source, "domain": "capsule", "image": str(path), "anatomy": label,
        })

    priority = {"KVASIR": 0, "SEE-AI": 1, "KID": 2}
    retained = []
    for copies in by_content.values():
        if len({row["anatomy"] for row in copies}) > 1:
            removed["conflicting_labels"] += len(copies)
            continue
        removed["duplicate_frames"] += len(copies) - 1
        retained.append(min(copies, key=lambda row: (priority[row["dataset"]], row["sample_id"])))
    train, validation = [], []
    for row in retained:
        if row["dataset"] == "KID" or row["group_id"] in validation_groups:
            validation.append(dict(row, split="validation"))
        else:
            train.append(dict(row, split="train"))
    if cap_normal:
        pathological = [row for row in train if row["anatomy"] != "normal"]
        counts = Counter(row["anatomy"] for row in pathological)
        if not counts:
            raise ValueError("Cannot cap normal frames without pathological training classes")
        normal = sorted((row for row in train if row["anatomy"] == "normal"), key=lambda row: row["sample_id"])
        keep = min(len(normal), max(counts.values()))
        train = pathological + random.Random(seed).sample(normal, keep)
        removed["normal_training_cap"] = len(normal) - keep
    train.sort(key=lambda row: row["sample_id"])
    validation.sort(key=lambda row: row["sample_id"])
    if {row["group_id"] for row in train} & {row["group_id"] for row in validation}:
        raise ValueError("Capsule Vision train and validation groups overlap")
    return train, validation, dict(removed)
