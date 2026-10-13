"""Stage 1: adapt the official ViTXL decoder to frozen GastroNet features."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json
from datetime import datetime, timezone

from src.utils.config import PROJECT_ROOT


def train_decoder(config, args):
    if args.device:
        config["device"] = args.device
    if args.steps is not None:
        config["steps"] = args.steps
    if config.get("training_mode") != "streaming":
        raise ValueError("Decoder training requires training_mode: streaming")
    from src.data.reconstruction_training import select_data
    from src.training.rae_stage1 import run_stage1

    if args.smoke:
        if args.resume:
            raise ValueError(
                "Resume a smoke run using its saved config.yaml without --smoke"
            )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        config.update(
            name="gastronet_stage1_smoke",
            epochs=1,
            steps=args.steps or 2,
            train_per_class=1,
            validation_per_class=1,
            batch_size=1,
            accumulation_steps=2,
            evaluate_every_epochs=1,
            log_every=1,
            workers=0,
            sample_per_class=1,
            export_decoder=f"outputs/smoke/rae_stage1/{stamp}/best.pt",
        )
    if args.check_only:
        from src.losses.reconstruction_lpips import perceptual_provenance
        from src.utils.files import file_hash

        _, _, _, summary = select_data(config)
        from src.models.rae_runtime import verify_assets
        from src.utils.config import load_settings

        verify_assets(
            load_settings(
                PROJECT_ROOT
                / config["generator"].get("assets_lock", "rae_models.lock.yaml")
            )
        )
        for key in ("weights", "decoder_checkpoint"):
            spec = config["generator"]
            if spec.get(key) and file_hash(PROJECT_ROOT / spec[key]) != spec.get(
                f"{key}_sha256"
            ):
                raise ValueError(f"Missing or changed pinned {key}")
        if config["losses"].get("lambda_lpips", 0):
            perceptual_provenance(config["perceptual"])
        print(
            json.dumps({"passed": True, "training_started": False, **summary}, indent=2)
        )
        return
    return run_stage1(config, args.resume)
