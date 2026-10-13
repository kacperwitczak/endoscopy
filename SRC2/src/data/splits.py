"""Fail closed on absent group IDs. Never infer patient IDs from image UUIDs."""

import random
from collections import Counter, defaultdict


def validate_splits(splits):
    paths, patients, videos, hashes = {}, {}, {}, {}
    for split, records in splits.items():
        for record in records:
            for mapping, value in (
                (paths, record["path"]),
                (patients, record.get("patient_id")),
                (videos, record.get("video_id")),
                (hashes, record.get("pixel_sha256")),
            ):
                if value:
                    key = value
                    if key in mapping and mapping[key] != split:
                        raise ValueError(
                            f"Leakage across {mapping[key]} and {split}: {key}"
                        )
                    mapping[key] = split
    return True


def grouped_split(
    records, seed=42, ratios=(0.75, 0.125, 0.125), allow_missing_groups=False
):
    if len(ratios) != 3 or any(x <= 0 for x in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("Three positive split ratios must sum to one")
    records = sorted(
        (r for r in records if not r.get("error")), key=lambda r: r["path"]
    )
    if not records:
        raise ValueError("No decodable images")
    missing = Counter(
        r["domain"] for r in records if not (r.get("patient_id") or r.get("video_id"))
    )
    if missing and not allow_missing_groups:
        raise ValueError(
            f"Missing patient/video IDs: {dict(missing)}; supply verified metadata CSV"
        )
    # Connected components join shared patients, videos and identical decoded pixels.
    # A video cannot cross splits even if supplied patient metadata is inconsistent.
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, record in enumerate(records):
        keys = [
            ("patient", "all", record.get("patient_id")),
            ("video", "all", record.get("video_id")),
            ("pixels", "all", record.get("pixel_sha256")),
        ]
        for kind, domain, value in keys:
            if not value:
                continue
            key = (kind, domain, value)
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[find(i)].append(record)
    units = list(groups.values())
    random.Random(seed).shuffle(units)
    units.sort(key=len, reverse=True)
    names = ("train", "validation", "test")
    result = {name: [] for name in names}
    counts = {name: Counter() for name in names}
    totals = Counter(r["domain"] for r in records)
    for unit in units:
        composition = Counter(r["domain"] for r in unit)

        # Minimize squared relative deviation from target frame counts per domain.
        def cost(name):
            delta = 0.0
            for domain, added in composition.items():
                target = totals[domain] * ratios[names.index(name)]
                before = counts[name][domain] / target - 1
                after = (counts[name][domain] + added) / target - 1
                delta += after**2 - before**2
            return delta

        name = min(names, key=cost)
        result[name].extend(unit)
        counts[name].update(composition)
    for name in names:
        result[name].sort(key=lambda r: r["path"])
        if set(counts[name]) != set(totals):
            raise ValueError(f"Not enough independent groups for all domains in {name}")
    validate_splits(result)
    return result


def split_policy(records, allow_missing_groups=False):
    missing = Counter(
        r["domain"]
        for r in records
        if not r.get("error") and not (r.get("patient_id") or r.get("video_id"))
    )
    return {
        "allow_missing_groups": allow_missing_groups,
        "missing_group_counts": dict(missing),
        "patient_video_leakage_verified": not bool(missing),
        "method": "available patient/video groups and pixel duplicate components; individual images otherwise",
        "limitation": "Unknown patient/video relationships may cross splits"
        if missing
        else None,
    }
