"""Bounded synthetic CycleDiff pretrain/joint GPU or CPU preflight."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import time

import torch

from src.data.cycle_latents import freeze_foundation
from src.models.cyclediff import CycleNetworks
from src.training.cyclediff import CycleEngine
from src.utils.config import PROJECT_ROOT, load_settings, write_json
from src.utils.cycle_config import validate_cycle_config
from src.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device")
    parser.add_argument(
        "--foundation",
        action="store_true",
        help="Also check frozen encoder/decoder on one synthetic image",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    config = load_settings(args.config)
    if args.device:
        config["device"] = args.device
    validate_cycle_config(config)
    seed_everything(config["seed"])
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    networks = CycleNetworks(config).to(device)
    engine = CycleEngine(networks, config)
    values = []
    for phase in ("pretrain", "joint"):
        engine.set_phase(phase)
        for _ in range(args.steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            losses, norms, stages = engine.update(
                lambda step, micro: (
                    torch.randn(config["batch_size"], 768, 16, 16, device=device),
                    torch.randn(config["batch_size"], 768, 16, 16, device=device),
                )
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row = {
                "phase": phase,
                "seconds": time.perf_counter() - start,
                "losses": losses,
                "gradient_norms": norms,
                "stages": stages,
            }
            values.append(row)
            print(json.dumps(row), flush=True)
    peak = (
        torch.cuda.max_memory_allocated(device) / 1024**3
        if device.type == "cuda"
        else None
    )
    foundation_checked = False
    if args.foundation:
        networks.cpu()
        foundation = freeze_foundation(config, device)
        with torch.inference_mode():
            latent = foundation.encode(torch.zeros(1, 3, 256, 256, device=device))
            image = foundation.decode(latent)
        if (
            latent.shape != (1, 768, 16, 16)
            or image.shape != (1, 3, 256, 256)
            or not bool(torch.isfinite(image).all())
        ):
            raise AssertionError("Frozen RAE contract failed")
        if any(p.requires_grad or p.grad is not None for p in foundation.parameters()):
            raise AssertionError("Foundation is not frozen")
        foundation_checked = True
    from datetime import datetime, timezone

    output = (
        PROJECT_ROOT
        / "outputs/preflight"
        / ("cyclediff_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    write_json(
        output / "metrics.json",
        {
            "passed": True,
            "updates": values,
            "peak_allocated_gib": peak,
            "effective_batch_per_domain": config["batch_size"]
            * config["accumulation_steps"],
            "foundation_checked": foundation_checked,
            "weights_exported": False,
        },
    )
    print(output)


if __name__ == "__main__":
    main()
