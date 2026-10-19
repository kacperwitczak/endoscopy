import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.audit import EXTENSIONS
from src.evaluation.inference import infer
from src.utils.config import digest, load_settings
from src.utils.seed import seed_everything

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="Image or directory")
    inputs.add_argument("--splits", help="Shared split manifest")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--config",
        help="CycleDiff experiment YAML; required to select the CycleDiff inference route",
    )
    parser.add_argument(
        "--direction", choices=("CE_TO_ENDO", "ENDO_TO_CE"), default="CE_TO_ENDO"
    )
    parser.add_argument("--sampling-steps", type=int, help="CycleDiff inference steps")
    args = parser.parse_args()
    seed_everything(42)
    if args.input:
        path = Path(args.input)
        paths = (
            [path]
            if path.is_file()
            else sorted(p for p in path.rglob("*") if p.suffix.lower() in EXTENSIONS)
        )
        domain = "ENDO" if args.config and args.direction == "ENDO_TO_CE" else "CE"
        records = [{"path": str(p.resolve()), "domain": domain} for p in paths]
        split = "external"
        split_digest = None
    else:
        manifest = json.loads(Path(args.splits).read_text(encoding="utf-8"))
        domain = "ENDO" if args.config and args.direction == "ENDO_TO_CE" else "CE"
        records = [r for r in manifest["splits"][args.split] if r["domain"] == domain]
        split = args.split
        split_digest = digest(manifest)
    if args.config:
        from src.evaluation.cyclediff import infer_cycle

        infer_cycle(
            args.checkpoint,
            records,
            args.output,
            args.device,
            args.direction,
            args.sampling_steps,
            load_settings(args.config),
        )
    else:
        if args.sampling_steps or args.direction != "CE_TO_ENDO":
            parser.error("--direction/--sampling-steps require a CycleDiff --config")
        infer(args.checkpoint, records, args.output, args.device, split, split_digest)
