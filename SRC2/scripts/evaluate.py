"""Content metrics or frozen polyp segmentation before/after translation."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.content import evaluate_generated
from src.utils.config import load_settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("content", "polyp", "reconstruction", "cycle"),
        default="content",
    )
    parser.add_argument(
        "--config", help="YAML configuration for frozen polyp comparison"
    )
    parser.add_argument(
        "--mapping", help="Existing input/output mapping for content metrics"
    )
    parser.add_argument(
        "--output",
        help="Empty directory inside SRC2; polyp defaults to a timestamped run",
    )
    parser.add_argument(
        "--device", help="Device override; content defaults to cpu, polyp uses its YAML"
    )
    parser.add_argument(
        "--perceptual-config",
        help="YAML with pinned perceptual assets to include LPIPS",
    )
    parser.add_argument(
        "--decoder",
        help="Reconstruction: trained decoder export, defaults to config export_decoder",
    )
    parser.add_argument(
        "--checkpoint", help="CycleDiff training checkpoint or inference export"
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Reconstruction comparison split",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=32,
        help="Reconstruction images per class; 0 means whole split",
    )
    args = parser.parse_args()
    if args.task == "cycle":
        if not args.config or not args.checkpoint or args.mapping:
            parser.error("cycle requires --config and --checkpoint")
        from src.evaluation.cyclediff import evaluate_cycle

        print(
            evaluate_cycle(
                args.checkpoint,
                load_settings(args.config),
                args.split,
                args.output,
                args.device,
                args.per_class,
            )
        )
        sys.exit(0)
    if args.task == "reconstruction":
        if not args.config or args.mapping or args.perceptual_config:
            parser.error(
                "reconstruction requires --config; use --decoder to compare an export"
            )
        from src.evaluation.decoder_comparison import compare_decoders

        config = load_settings(args.config)
        if args.device:
            config["device"] = args.device
        compare_decoders(config, args.decoder, args.split, args.per_class, args.output)
        sys.exit(0)
    if args.task == "polyp":
        if not args.config or args.mapping or args.perceptual_config:
            parser.error(
                "polyp requires --config; --mapping/--perceptual-config are for content"
            )
        from src.evaluation.polyp_segmentation import evaluate_polyp

        config = load_settings(args.config)
        if args.device is not None:
            config["device"] = args.device
        print(json.dumps(evaluate_polyp(config, args.output), indent=2))
        sys.exit(0)
    if not args.mapping or not args.output or args.config:
        parser.error("content requires --mapping and --output; --config is for polyp")
    perceptual = None
    if args.perceptual_config:
        from src.losses.reconstruction_lpips import load_reconstruction_lpips

        perceptual, _ = load_reconstruction_lpips(
            load_settings(args.perceptual_config)["perceptual"], args.device or "cpu"
        )
    print(
        json.dumps(
            evaluate_generated(
                args.mapping, args.output, args.device or "cpu", perceptual
            ),
            indent=2,
        )
    )
