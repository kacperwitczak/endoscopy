"""Audit first. Split failure preserves audit outputs and never creates unsafe splits."""

import argparse
import json
import subprocess
import sys

from src.data.audit import audit, scan, summarize
from src.data.preprocessing import PreprocessConfig
from src.data.splits import grouped_split, split_policy
from src.data.visualization import generate_grids
from src.utils.config import PROJECT_ROOT, digest, load_config, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs/data/default.yaml")
    )
    parser.add_argument(
        "--reuse-audit",
        action="store_true",
        help="Reuse manifest only if config matches",
    )
    parser.add_argument("--allow-missing-groups", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = PROJECT_ROOT / "data/manifests/inventory.json"
    if args.reuse_audit and manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["config_digest"] != digest(config):
            raise ValueError("Config changed; rerun audit")
        records = saved["records"]
    else:
        records = audit(scan(config), config["audit_workers"])
        write_json(manifest, {"config_digest": digest(config), "records": records})
    summary = summarize(records)
    reports = PROJECT_ROOT / "data/protocol"
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / "dataset_audit.json", summary)
    write_json(
        PROJECT_ROOT / "outputs/figures/sample_provenance.json",
        generate_grids(
            records,
            PROJECT_ROOT / "outputs/figures",
            PreprocessConfig(**config["preprocessing"]),
            config["seed"],
        ),
    )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    write_json(
        reports / "audit_provenance.json",
        {
            "config": config,
            "config_digest": digest(config),
            "git_commit": commit,
            "python": sys.version,
            "manifest_digest": digest(records),
        },
    )
    try:
        splits = grouped_split(
            records,
            config["seed"],
            config["split"]["ratios"],
            args.allow_missing_groups,
        )
    except ValueError as error:
        write_json(
            reports / "data_gate.json",
            {"ready_for_training": False, "reason": str(error)},
        )
        print(f"AUDIT COMPLETE; TRAINING BLOCKED: {error}")
        return 2
    policy = split_policy(records, args.allow_missing_groups)
    write_json(
        PROJECT_ROOT / "data/splits/splits.json",
        {
            "seed": config["seed"],
            "manifest_digest": digest(records),
            "policy": policy,
            "splits": splits,
        },
    )
    write_json(
        reports / "data_gate.json",
        {"ready_for_training": True, "split_digest": digest(splits), "policy": policy},
    )
    print("AUDIT AND GROUPED SPLITS COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
