"""Train CUT/FastCUT/CycleGAN or reconstruct with a frozen GastroNet encoder."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Editable YAML experiment config"
    )
    parser.add_argument(
        "--resume", help="Resume using unchanged config and code from the checkpoint"
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--phase",
        choices=("all", "pretrain", "joint", "robustness"),
        help="CycleDiff phase only",
    )
    parser.add_argument(
        "--initialize",
        help="CycleDiff: early or completed pretrain checkpoint for a new joint run",
    )
    parser.add_argument(
        "--steps", type=int, help="Limit decoder or CycleDiff training updates"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate decoder data and pinned weights without training",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Small decoder reconstruction test"
    )
    args = parser.parse_args()
    config = load_settings(args.config)
    if config.get("training_mode") == "cyclediff":
        from src.cli.cyclediff import train_cycle_cli

        run = train_cycle_cli(config, args)
        if run is not None:
            print(run)
        return
    if args.phase or args.initialize:
        parser.error("--phase and --initialize apply only to CycleDiff")
    if "model" in config:
        if args.steps is not None or args.check_only or args.smoke:
            parser.error(
                "--steps, --check-only and --smoke apply to decoder reconstruction; use check.py for GAN diagnostics"
            )
        if args.device:
            config["device"] = args.device
        from src.training.trainer import train

        run = train(config, args.resume)
        print(run)
    else:
        if args.steps is not None and args.steps < 1:
            parser.error("--steps must be positive")
        from src.cli.reconstruction import train_decoder

        train_decoder(config, args)


if __name__ == "__main__":
    main()
