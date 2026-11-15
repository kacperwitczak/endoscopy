"""Group-level split assignment and validation. Requires only the standard library."""

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


DOMAINS = ("classic", "capsule")
ROLES = ("translator_train", "translator_posttrain", "translator_val",
         "expert_train", "expert_val", "test")
QUOTAS = {
    False: {"translator_train": .95, "translator_val": .05},
    True: {"translator_posttrain": .10, "translator_val": .05,
           "expert_train": .55, "expert_val": .10, "test": .20},
}
FIELDS = ("sample_id", "group_id", "study_id", "dataset", "domain", "image", "mask", "anatomy")


def decode_mask(image):
    import numpy as np

    if image.mode in ("P", "1", "I") or image.mode.startswith("I;"):
        values = np.asarray(image)
    else:
        values = np.asarray(image.convert("L"))
    return values >= (1 if values.max() <= 1 else 128)


def annotated(row):
    return bool(row["anatomy"] or row["mask"])


def read_manifest(path, assigned=True):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(FIELDS) | ({"split"} if assigned else set())
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing CSV fields: {sorted(required - set(reader.fieldnames or ()))}")
        rows = []
        for raw in reader:
            if None in raw or any(raw[k] is None for k in required):
                raise ValueError(f"Malformed CSV row {reader.line_num}")
            row = {k: (v or "").strip() for k, v in raw.items()}
            for field in ("image", "mask"):
                if row[field]:
                    row[field] = str((path.parent / row[field]).resolve())
            rows.append(row)
    validate(rows, assigned)
    return rows


def validate(rows, assigned=True):
    if not rows:
        raise ValueError("Empty manifest")
    samples, images, studies, splits = set(), set(), {}, {}
    for r in rows:
        if not all(r[k] for k in ("sample_id", "group_id", "study_id", "dataset", "image")):
            raise ValueError(f"Missing sample/group/study/dataset/image: {r}")
        if r["domain"] not in DOMAINS:
            raise ValueError(f"Unknown domain: {r['domain']}")
        if r["sample_id"] in samples or Path(r["image"]) in images:
            raise ValueError(f"Repeated frame: {r['sample_id']} (one row per original frame)")
        samples.add(r["sample_id"])
        images.add(Path(r["image"]))
        group = r["group_id"]
        if studies.setdefault(r["study_id"], group) != group:
            raise ValueError(f"Study assigned to multiple groups: {r['study_id']}")
        if assigned and (r["split"] not in ROLES or splits.setdefault(group, r["split"]) != r["split"]):
            raise ValueError(f"Invalid or conflicting split for {group}")


def _counts(size, ratios):
    counts = {s: math.floor(size * w) for s, w in ratios.items()}
    order = sorted(ratios, key=lambda s: size * ratios[s] - counts[s], reverse=True)
    for role in order[:size - sum(counts.values())]:
        counts[role] += 1
    return counts


def assign_splits(rows, seed):
    """Balance independent groups by domain, dataset and available task labels."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    rng = random.Random(seed)
    assigned = {}
    for labelled, ratios in QUOTAS.items():
        signatures = {}
        for group, records in sorted(grouped.items()):
            if any(annotated(r) for r in records) != labelled:
                continue
            features = set()
            for r in records:
                domain = r["domain"]
                features.update([("domain", domain), ("dataset", domain, r["dataset"])])
                if r["mask"]:
                    features.add(("mask", domain))
                if r["anatomy"]:
                    features.add(("anatomy", domain, r["anatomy"]))
            signatures[group] = sorted(features)
        totals = Counter(key for features in signatures.values() for key in features)
        remaining = _counts(len(signatures), ratios)
        used = {role: Counter() for role in ratios}
        groups = list(signatures)
        rng.shuffle(groups)
        groups.sort(key=lambda g: min(totals[f] for f in signatures[g]))
        for group in groups:
            features = signatures[group]

            def deficit(role):
                return sum((ratios[role] * totals[f] - used[role][f])
                           / max(ratios[role] * totals[f], 1) for f in features)

            candidates = [role for role in ratios if remaining[role]]
            role = max(candidates, key=deficit)
            assigned[group] = role
            used[role].update(features)
            remaining[role] -= 1
    result = [dict(r, split=assigned[r["group_id"]]) for r in rows]
    validate(result)
    return result


def write_manifest(path, rows):
    """Keep paths portable relative to the new manifest, also across Windows drives."""
    import os

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for field in ("image", "mask"):
                if out[field]:
                    try:
                        out[field] = os.path.relpath(out[field], path.parent)
                    except ValueError:  # Another Windows drive.
                        pass
            writer.writerow(out)


def split_summary(rows):
    summary = []
    for domain in DOMAINS:
        for role in ROLES:
            subset = [r for r in rows if r["domain"] == domain and r["split"] == role]
            coverage = defaultdict(set)
            for r in subset:
                if r["mask"]:
                    coverage["mask"].add(r["group_id"])
                if r["anatomy"]:
                    coverage["anatomy/" + r["anatomy"]].add(r["group_id"])
            summary.append(dict(domain=domain, split=role, frames=len(subset),
                                studies=len({r["study_id"] for r in subset}),
                                groups=len({r["group_id"] for r in subset}),
                                labelled_groups={k: len(v) for k, v in sorted(coverage.items())}))
    return summary


def audit_files(rows):
    """Stream decoded RGB hashes and count positive/negative groups in annotated masks."""
    import hashlib
    from PIL import Image

    seen, mask_groups = {}, defaultdict(lambda: defaultdict(set))
    for r in rows:
        with Image.open(r["image"]) as im:
            rgb = im.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).digest()
            if digest in seen:
                raise ValueError(f"Duplicate RGB frame: {r['sample_id']} and {seen[digest]}")
            seen[digest] = r["sample_id"]
        if r["mask"]:
            with Image.open(r["mask"]) as mask:
                if mask.size != rgb.size:
                    raise ValueError(f"Mask geometry mismatch: {r['sample_id']}")
                kind = "positive" if decode_mask(mask).any() else "negative"
                mask_groups[r["domain"], r["split"]][kind].add(r["group_id"])
    return mask_groups
