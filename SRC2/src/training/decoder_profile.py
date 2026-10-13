"""Short decoder throughput diagnostic; excludes validation and never exports weights."""

import json
import math
import time

import numpy as np
import torch

from src.data.reconstruction import ReconstructionSampler
from src.data.reconstruction_training import (
    make_loader,
    select_data,
    training_exclusions,
)
from src.losses.reconstruction import ReconstructionLoss
from src.losses.reconstruction_lpips import load_reconstruction_lpips
from src.models.generators.factory import create_generator
from src.training.decoder_ema import DecoderEMA
from src.utils.artifacts import create_run
from src.utils.config import PROJECT_ROOT, write_json
from src.utils.seed import seed_everything


def measure_decoder(config, steps):
    seed_everything(config["seed"])
    prep, _, selected, summary = select_data(config)
    network = create_generator(config["generator"], config["device"]).train()
    perceptual = None
    if config["losses"].get("lambda_lpips", 0):
        perceptual, _ = load_reconstruction_lpips(
            config["perceptual"], config["device"]
        )
    criterion = ReconstructionLoss(config["losses"], perceptual)
    from utils.optim_utils import build_optimizer, build_scheduler

    parameters = [p for p in network.decoder.parameters() if p.requires_grad]
    optim_config = {
        "optimizer": dict(config["optimizer"]),
        "scheduler": config["scheduler"],
    }
    optimizer, _ = build_optimizer(parameters, optim_config)
    scheduler, _ = build_scheduler(
        optimizer, summary["updates_per_epoch"], optim_config
    )
    ema = (
        DecoderEMA(network.decoder, config["ema_decay"])
        if config.get("ema_decay")
        else None
    )
    run = create_run(
        PROJECT_ROOT / "outputs/preflight",
        config["name"],
        config,
        {
            "purpose": "isolated decoder timing; excludes validation and export",
            "warmup_updates": 2,
        },
    )
    sampler = ReconstructionSampler(
        selected["train"],
        config["seed"],
        config.get("balanced_extra_fraction", 0),
        excluded_classes=training_exclusions(config),
    )
    loader = make_loader(
        selected["train"], prep, config, training=True, sampler=sampler
    )
    iterator = iter(loader)
    cuda = str(config["device"]).startswith("cuda")

    def synchronize():
        if cuda:
            torch.cuda.synchronize(config["device"])

    values = []
    if cuda:
        torch.cuda.reset_peak_memory_stats(config["device"])
    try:
        for step in range(steps + 2):
            local_update = step % summary["updates_per_epoch"]
            if step and local_update == 0:
                sampler.epoch += 1
                iterator = iter(loader)
            update_images = min(
                sampler.epoch_size
                - local_update * config["batch_size"] * config["accumulation_steps"],
                config["batch_size"] * config["accumulation_steps"],
            )
            micro_count = math.ceil(update_images / config["batch_size"])
            optimizer.zero_grad(set_to_none=True)
            synchronize()
            start = time.perf_counter()
            for _ in range(micro_count):
                x, _ = next(iterator)
                x = x.to(config["device"], non_blocking=True)
                with torch.no_grad():
                    latent = network(x, [11], encode_only=True)[0].detach()
                    tau = config.get("noise_tau", 0)
                    if tau:
                        latent = latent + tau * torch.rand(
                            (len(x), 1, 1, 1), device=x.device
                        ) * torch.randn_like(latent)
                loss, terms = criterion(x, network.decode_latent(latent, prep.size))
                scalars = torch.stack(
                    [loss.detach(), *(v.detach() for v in terms.values())]
                ).cpu()
                if (
                    not torch.isfinite(scalars).all()
                    or scalars.abs().max() > config["max_loss"]
                ):
                    raise FloatingPointError("Invalid profile loss")
                (loss * (len(x) / update_images)).backward()
                del loss, terms, latent
            synchronize()
            after_compute = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(
                parameters,
                config.get("gradient_clip_norm") or float("inf"),
                error_if_nonfinite=True,
            )
            used_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            synchronize()
            after_optimizer = time.perf_counter()
            if ema:
                ema.update(network.decoder)
            synchronize()
            end = time.perf_counter()
            record = {
                "update": step + 1,
                "warmup": step < 2,
                "images": update_images,
                "microbatches": micro_count,
                "lr": used_lr,
                "compute_and_data_seconds": after_compute - start,
                "optimizer_seconds": after_optimizer - after_compute,
                "ema_seconds": end - after_optimizer,
                "total_seconds": end - start,
            }
            values.append(record)
            print(json.dumps(record), flush=True)
        if network.encoder.training or any(
            p.grad is not None for p in network.encoder.parameters()
        ):
            raise RuntimeError("Frozen encoder invariant violated")
        result = {
            "updates": values,
            "mean_seconds_per_update": float(
                np.mean([r["total_seconds"] for r in values[2:]])
            ),
            "training_images_per_second": sum(r["images"] for r in values[2:])
            / sum(r["total_seconds"] for r in values[2:]),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(config["device"])
            / 1024**3
            if cuda
            else None,
            "phase": "isolated RAE decoder reconstruction with frozen GastroNet encoder",
        }
        write_json(run / "metrics.json", result)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        # Release Windows worker processes even if the diagnostic fails.
        del iterator, loader
    return run
