"""Training-only exploratory sampling. No patient IDs or held-out results invented."""

import random
from collections import Counter


def pilot_manifest(records, seed=42, per_domain=512):
    from src.utils.validation import integer

    integer(per_domain, "per_domain")
    rng = random.Random(seed)
    selected = []
    for domain in ("CE", "ENDO"):
        rows = sorted(
            (r for r in records if r["domain"] == domain and not r.get("error")),
            key=lambda r: r["path"],
        )
        if not rows:
            raise ValueError(f"Empty domain: {domain}")
        selected.extend(rng.sample(rows, min(per_domain, len(rows))))
    selected.sort(key=lambda r: (r["domain"], r["path"]))
    return {
        "purpose": "exploratory_train_only",
        "seed": seed,
        "limitations": [
            "No held-out validation/test set",
            "ENDO patient/video independence unknown",
            "Anatomy, pathology and device confounds unresolved",
            "Not eligible for final benchmark",
        ],
        "class_counts": {
            d: dict(Counter(r["label"] for r in selected if r["domain"] == d))
            for d in ("CE", "ENDO")
        },
        "splits": {"train": selected, "validation": [], "test": []},
    }
