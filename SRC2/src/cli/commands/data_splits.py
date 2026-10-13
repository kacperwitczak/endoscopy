"""Create shared splits from the completed audit without decoding raw data again."""

import argparse
import json
from collections import Counter

from src.data.splits import grouped_split, split_policy
from src.utils.config import PROJECT_ROOT, digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing-groups", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", nargs=3, type=float, default=(0.75, 0.125, 0.125))
    args = parser.parse_args()
    inventory = json.loads(
        (PROJECT_ROOT / "data/manifests/inventory.json").read_text(encoding="utf-8")
    )
    records = inventory["records"]
    splits = grouped_split(records, args.seed, args.ratios, args.allow_missing_groups)
    policy = split_policy(records, args.allow_missing_groups)
    write_json(
        PROJECT_ROOT / "data/splits/splits.json",
        {
            "seed": args.seed,
            "ratios": args.ratios,
            "manifest_digest": digest(records),
            "policy": policy,
            "splits": splits,
        },
    )
    write_json(
        PROJECT_ROOT / "data/protocol/data_gate.json",
        {"ready_for_training": True, "split_digest": digest(splits), "policy": policy},
    )
    write_json(
        PROJECT_ROOT / "data/protocol/split_summary.json",
        {
            "seed": args.seed,
            "ratios": args.ratios,
            "policy": policy,
            "splits": {
                s: {
                    d: {
                        "images": sum(r["domain"] == d for r in rows),
                        "labels": dict(
                            Counter(
                                r.get("label", "unknown")
                                for r in rows
                                if r["domain"] == d
                            )
                        ),
                        "known_patients": len(
                            {
                                r["patient_id"]
                                for r in rows
                                if r["domain"] == d and r.get("patient_id")
                            }
                        ),
                        "known_videos": len(
                            {
                                r["video_id"]
                                for r in rows
                                if r["domain"] == d and r.get("video_id")
                            }
                        ),
                    }
                    for d in ("CE", "ENDO")
                }
                for s, rows in splits.items()
            },
        },
    )
    print(
        json.dumps(
            {
                "counts": {
                    s: {d: sum(r["domain"] == d for r in rows) for d in ("CE", "ENDO")}
                    for s, rows in splits.items()
                },
                "policy": policy,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
