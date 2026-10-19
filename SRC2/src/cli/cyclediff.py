"""Command integration for the independent CycleDiff-RAE experiment."""

import copy
import json
from datetime import datetime, timezone

from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.cycle_config import validate_cycle_config


def train_cycle_cli(config, args):
    if args.device:
        config["device"] = args.device
    validate_cycle_config(config)
    phase = args.phase or config.get("run_phase", "all")
    if phase == "robustness":
        if args.check_only or args.initialize:
            raise ValueError(
                "Robustness uses its own decoder-only trainer, not --initialize/--check-only"
            )
        settings = config["robustness"]
        decoder_config = load_settings(PROJECT_ROOT / settings["base_config"])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        decoder_config.update(
            name="gastronet_decoder_robustness",
            device=config["device"],
            generator=copy.deepcopy(config["generator"]),
            noise_tau=settings["noise_tau"],
            epochs=settings["epochs"],
            ema_decay=0.0,
            export_decoder=f"outputs/decoder_robustness/{stamp}/best.pt",
        )
        decoder_config["optimizer"]["lr"] = settings["lr"]
        decoder_config["losses"] = {
            "lambda_l1": 1.0,
            "lambda_lpips": 1.0,
            "lambda_ssim": 0.0,
            "lambda_edge": 0.0,
        }
        decoder_config["scheduler"] = {
            "type": "cosine",
            "warmup_epochs": 0,
            "decay_end_epoch": settings["epochs"],
            "base_lr": settings["lr"],
            "final_lr": settings["lr"] / 10,
            "warmup_from_zero": False,
        }
        # Resume with the saved decoder run config directly, not the Cycle YAML.
        if args.resume:
            raise ValueError(
                "Resume robustness using the decoder run's saved config.yaml"
            )
        from src.cli.reconstruction import train_decoder

        return train_decoder(decoder_config, args)
    if args.smoke:
        raise ValueError(
            "Use check.py --kind cycle for bounded synthetic smoke tests; --steps limits real training"
        )
    if args.check_only:
        from src.data.cycle_latents import LatentCache
        from src.utils.cycle_state import cycle_provenance

        cache = LatentCache(config)
        try:
            provenance = cycle_provenance(config, cache)
            print(
                json.dumps(
                    {
                        "passed": True,
                        "training_started": False,
                        "counts": cache.manifest["counts"],
                        "provenance": provenance,
                    },
                    indent=2,
                )
            )
        finally:
            cache.close()
        return
    from src.training.cyclediff import run_cycle

    return run_cycle(config, phase, args.resume, args.initialize, args.steps)
