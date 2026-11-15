import argparse
import json
from pathlib import Path

from .shared.manifest import assign_splits, audit_files, read_manifest, split_summary, write_manifest


def main():
    parser = argparse.ArgumentParser(description="Bidirectional endoscopy benchmarks")
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Assign groups from a CSV inventory to the six roles")
    split.add_argument("inventory", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--seed", type=int, default=42)
    check = commands.add_parser("check", help="Validate group boundaries and report annotation coverage")
    check.add_argument("manifest", type=Path)
    check.add_argument("--files", action="store_true", help="Read pixels, check duplicates and count mask coverage")
    run = commands.add_parser("run", help="Run the selected benchmark on the manifest")
    run.add_argument("config", type=Path)
    run.add_argument("--protocol", choices=("frozen", "training", "both"), default="both")
    run.add_argument("--output", type=Path, help="Parent directory for unique runs")
    args = parser.parse_args()
    if args.command == "run":
        from .runner import run as benchmark

        benchmark(args.config, args.protocol, args.output)
        return
    if args.command == "split":
        rows = read_manifest(args.inventory, assigned=False)
        if any(r.get("split") for r in rows):
            parser.error("Input already has assigned groups. Use check on the existing split.")
        rows = assign_splits(rows, args.seed)
        write_manifest(args.output, rows)
    else:
        rows = read_manifest(args.manifest)
    summary = split_summary(rows)
    if args.command == "check" and args.files:
        masks = audit_files(rows)
        for item in summary:
            counts = masks[item["domain"], item["split"]]
            item["polyp_groups"] = {k: len(counts[k]) for k in ("positive", "negative")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
