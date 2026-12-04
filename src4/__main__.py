"""Train restoration models and translate new images."""

import argparse
import json
import sys
from pathlib import Path

from .paths import SRC4

# Existing model and benchmark packages are read-only dependencies.
sys.dont_write_bytecode = True


def training_config(method, config, *, resume=None):
    if config is not None:
        return config
    legacy = SRC4 / "configs/train.yaml"
    shared = SRC4 / "configs/train_hyperkvasir_90_10.yaml"
    if method == "dit":
        return legacy
    if resume is not None:
        sidecar = resume.resolve().parent / "config.json"
        if not sidecar.is_file():
            return legacy
        saved_data = json.loads(sidecar.read_text(encoding="utf-8"))["data"]
        if not saved_data.get("always_downsample"):
            return legacy
    return shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create the grouped benchmark manifest")
    prepare.add_argument("inventory", type=Path, help="CSV in the colleague's inventory format")
    prepare.add_argument("--output", type=Path, default=SRC4 / "data/splits.csv")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--assigned", action="store_true", help="Use split assignments supplied in the CSV")
    prepare.add_argument("--audit-images", action="store_true", help="Check for decoded duplicates and mask geometry")

    telea = commands.add_parser("prepare-telea", help="Cache cleaned left-corner ENDO overlays")
    telea.add_argument("--config", type=Path)
    telea.add_argument("--manifest", type=Path)
    telea.add_argument("--method", choices=("gan", "fastcut", "unet", "dit"), default="gan")

    train = commands.add_parser("train", help="Train one translator on artificial ENDO pairs")
    train.add_argument("method", choices=("gan", "fastcut", "unet", "dit"))
    train.add_argument("--config", type=Path)
    train.add_argument("--manifest", type=Path)
    train.add_argument("--device", help="Override the config, for example cpu or cuda:0")
    train.add_argument("--epochs", type=int, help="Override the configured number of epochs")
    train.add_argument("--resume", type=Path, help="Resume from latest.pt after the last completed epoch")
    train.add_argument("--resume-output", type=Path, help="Continue a checkpoint in a new run directory")
    train.add_argument("--enable-vertical-flip-on-resume", action="store_true",
                       help="Enable vertical flips from the next epoch of a resumed run")
    train.add_argument("--no-telea", action="store_true", help="Use the original frames for legacy runs")

    restore = commands.add_parser("restore", help="Restore an image or directory to ENDO style")
    restore.add_argument("checkpoint", type=Path)
    restore.add_argument("input", type=Path)
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--device", default="auto")
    restore.add_argument("--steps", type=int)
    restore.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from .data import prepare_manifest

            summary = prepare_manifest(
                args.inventory, args.output, seed=args.seed, assigned=args.assigned, audit=args.audit_images
            )
            print(json.dumps(summary, indent=2))
        elif args.command == "prepare-telea":
            from .config import load_config
            from .telea_cache import prepare_telea

            config = load_config(training_config(args.method, args.config), args.method,
                                 manifest=args.manifest, device="cpu")
            if not config["data"].get("telea_cache"):
                raise ValueError("Set data.telea_cache in the training configuration")
            directory, summary = prepare_telea(config["data"])
            print(directory)
            print(json.dumps(summary, indent=2))
        elif args.command == "train":
            from .config import load_config
            from .training import run_training

            if args.enable_vertical_flip_on_resume and args.resume is None:
                train.error("--enable-vertical-flip-on-resume requires --resume")
            if args.resume_output is not None and args.resume is None:
                train.error("--resume-output requires --resume")
            profile = training_config(args.method, args.config, resume=args.resume)
            config = load_config(profile, args.method, manifest=args.manifest, device=args.device, epochs=args.epochs)
            if args.resume is not None and args.config is None:
                sidecar = args.resume.resolve().parent / "config.json"
                if sidecar.is_file():
                    saved_data = json.loads(sidecar.read_text(encoding="utf-8"))["data"]
                    if "vertical_flip" in saved_data:
                        config["data"]["vertical_flip"] = saved_data["vertical_flip"]
                    else:
                        config["data"].pop("vertical_flip", None)
            if args.no_telea:
                config["data"].pop("telea_cache", None)
            if args.enable_vertical_flip_on_resume:
                config["data"]["vertical_flip"] = True
            run_training(config, resume=args.resume,
                         enable_vertical_flip_on_resume=args.enable_vertical_flip_on_resume,
                         resume_output=args.resume_output)
        else:
            import torch

            from .inference import restore_files

            device = args.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            print(restore_files(
                args.checkpoint, args.input, args.output, device=device, steps=args.steps, seed=args.seed
            ))
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
