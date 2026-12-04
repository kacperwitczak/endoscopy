"""Data selection for the Kvasir-Capsule to AIIMS classification benchmark."""

from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from .inference import IMAGE_SUFFIXES


CLASSES = (
    "normal", "pylorus", "ileocecal_valve", "angioectasia", "bleeding",
    "erosion", "erythema", "foreign_body", "lymphangiectasia", "reduced_view", "ulcer",
    "ampulla_of_vater", "blood_hematin", "polyp",
)
AIIMS_COUNTS = {
    "normal": 3526, "angioectasia": 37, "bleeding": 334, "erosion": 49,
    "erythema": 17, "foreign_body": 48, "lymphangiectasia": 155, "ulcer": 181,
    "polyp": 11, "worms": 27,
}
TEST_CLASSES = tuple(label for label in CLASSES if label in AIIMS_COUNTS)
ALL_LABELS = (*CLASSES, "worms")
LABELS = {
    "normal": "normal", "normalcleanmucosa": "normal",
    "pylorus": "pylorus", "ileocecalvalve": "ileocecal_valve",
    "angiectasia": "angioectasia", "angioectasia": "angioectasia",
    "blood": "bleeding", "bloodfresh": "bleeding", "bleeding": "bleeding",
    "erosion": "erosion", "erythema": "erythema", "erythematous": "erythema",
    "foreignbody": "foreign_body", "foreignbodies": "foreign_body",
    "lymphangiectasia": "lymphangiectasia", "reducedmucosalview": "reduced_view",
    "ulcer": "ulcer", "polyp": "polyp", "worms": "worms",
    "ampullaofvater": "ampulla_of_vater", "bloodhematin": "blood_hematin",
}


def canonical_label(name):
    return LABELS.get("".join(char for char in name.casefold() if char.isalnum()))


def kvasir_pool(manifest_rows):
    inventory = defaultdict(list)
    for row in manifest_rows:
        if row["domain"] != "capsule" or row["dataset"] != "kvasir_capsule":
            continue
        path = Path(row["image"])
        label = canonical_label(path.parent.name)
        if label in CLASSES:
            inventory[path.stem.casefold()].append(dict(row, anatomy=label))
    ambiguous = sorted(stem for stem, frames in inventory.items()
                       if len({row["anatomy"] for row in frames}) > 1)
    duplicates = set(ambiguous)
    rows = [min(frames, key=lambda row: row["sample_id"]) for stem, frames in inventory.items()
            if stem not in duplicates]
    missing = [row["image"] for row in rows if not Path(row["image"]).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} Kvasir frames missing from local data: {missing[:5]}")
    if {row["anatomy"] for row in rows} != set(CLASSES):
        raise ValueError("The local Kvasir pool must contain all 14 training classes")
    return sorted(rows, key=lambda row: row["sample_id"]), ambiguous


def grouped_train_validation(rows, seed, fold_count=5):
    coverage = defaultdict(set)
    for row in rows:
        coverage[row["anatomy"]].add(row["group_id"])
    pinned = {group for groups in coverage.values() if len(groups) == 1 for group in groups}
    eligible = [row for row in rows if row["group_id"] not in pinned]
    groups = [row["group_id"] for row in eligible]
    if len(set(groups)) < fold_count:
        raise ValueError("Too few Kvasir recordings remain for grouped validation")

    labels = [row["anatomy"] for row in eligible]
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    expected = set(coverage)
    target_groups = len({row["group_id"] for row in rows}) / fold_count
    candidates = []
    for _, indices in splitter.split(labels, labels, groups):
        valid_groups = {groups[index] for index in indices}
        train = [row for row in rows if row["group_id"] not in valid_groups]
        val = [row for row in rows if row["group_id"] in valid_groups]
        valid_classes = {row["anatomy"] for row in val}
        if {row["anatomy"] for row in train} == expected and len(valid_classes) >= 2:
            score = (len(valid_classes.intersection(TEST_CLASSES)), len(valid_classes),
                     -abs(len(valid_groups) - target_groups))
            candidates.append((score, train, val))
    if not candidates:
        raise ValueError("No recording split retains all classes in training and two in validation")
    _, train, val = max(candidates, key=lambda candidate: candidate[0])
    return [dict(row, split="train") for row in train], [dict(row, split="validation") for row in val]


def aiims_test(directory):
    """Read the class-folder release of the CV2024 test set and verify its published counts."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Extract the class-folder AIIMS test release to {directory}")
    rows, counts = [], Counter()
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        label = canonical_label(path.parent.name)
        if label not in AIIMS_COUNTS:
            continue
        counts[label] += 1
        rows.append({
            "sample_id": "aiims/" + path.relative_to(directory).as_posix(),
            "image": str(path),
            "anatomy": label,
            "dataset": "cv2024_aiims",
            "split": "test" if label in TEST_CLASSES else "diagnostic",
        })
    if counts != AIIMS_COUNTS:
        raise ValueError(f"AIIMS class counts do not match CV2024. Found {dict(counts)}; expected {AIIMS_COUNTS}")
    return rows


def describe(rows):
    return {
        "frames": len(rows),
        "recordings": sorted({row["group_id"] for row in rows if "group_id" in row}),
        "class_counts": dict(Counter(row["anatomy"] for row in rows)),
    }
