"""Isolated RAE decoder reconstruction training with a frozen GastroNet encoder.

Only decoder parameters receive gradients and optimizer updates.
"""

import json
import math
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone

import torch

from src.data.reconstruction import ReconstructionSampler
from src.data.reconstruction_training import (
    make_loader,
    select_data,
    training_exclusions,
)
from src.data.sampling import choose_class_samples
from src.evaluation.reconstruction_streaming import assess
from src.losses.reconstruction import ReconstructionLoss
from src.models.generators.factory import create_generator
from src.training.reconstruction_preview import preview_rows, save_preview
from src.training.timing import TrainingTiming
from src.utils.artifacts import create_run
from src.utils.checkpoints import clone_checkpoint
from src.utils.config import PROJECT_ROOT, digest, write_json
from src.utils.files import file_hash
from src.utils.reconstruction_checkpoints import restore_state, save_state
from src.utils.seed import preserve_random_state, seed_everything


def run_stage1(config, resume=None):
    seed_everything(config["seed"])
    prep, manifest, selected, summary = select_data(config)
    total, updates_per_epoch = summary["total_updates"], summary["updates_per_epoch"]
    print(json.dumps(summary, indent=2), flush=True)
    perceptual, perceptual_source = None, None
    if config["losses"].get("lambda_lpips", 0):
        from src.losses.reconstruction_lpips import load_reconstruction_lpips

        perceptual, perceptual_source = load_reconstruction_lpips(
            config["perceptual"], config["device"]
        )
    network = create_generator(config["generator"], config["device"])
    from utils.optim_utils import build_optimizer, build_scheduler

    optim_config = {"optimizer": config["optimizer"], "scheduler": config["scheduler"]}
    optimizer, _ = build_optimizer(
        [p for p in network.decoder.parameters() if p.requires_grad], optim_config
    )
    decoder_parameters = {
        id(p) for p in network.decoder.parameters() if p.requires_grad
    }
    optimized_parameters = {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    if optimized_parameters != decoder_parameters or any(
        p.requires_grad and id(p) not in decoder_parameters
        for p in network.parameters()
    ):
        raise RuntimeError("Only RAE decoder parameters may be trainable and optimized")
    scheduler, _ = build_scheduler(optimizer, updates_per_epoch, optim_config)
    criterion = ReconstructionLoss(config["losses"], perceptual).to(config["device"])
    extras = {"scheduler": scheduler}
    ema = None
    if config.get("ema_decay", 0):
        from src.training.decoder_ema import DecoderEMA

        ema = DecoderEMA(network.decoder, config["ema_decay"])
        extras["ema"] = ema
    import importlib.metadata
    import platform
    import subprocess

    from src.utils.provenance import source_snapshot

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    provenance = {
        "encoder": network.provenance,
        "selection_digest": digest(selected),
        "splits_sha256": file_hash(PROJECT_ROOT / config["splits"]),
        "preprocessed_cache": summary.get("preprocessed_cache"),
        "split_policy": manifest.get("policy"),
        "source_snapshot": source_snapshot(PROJECT_ROOT),
        "torch": torch.__version__,
        "perceptual": perceptual_source,
        "environment": {
            "python": platform.python_version(),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "packages": {
                n: importlib.metadata.version(n)
                for n in ("torch", "numpy", "Pillow", "lpips", "torchvision")
            },
        },
        "git_commit": commit,
        "git_dirty": dirty,
        "protocol": "decoder-only RAE adaptation with frozen GastroNet encoder, AdamW cosine, reconstruction losses and optional EMA; medical data geometry, lower LR, no latent noise, CPU EMA and sample-weighted accumulation adaptation",
    }
    root = (PROJECT_ROOT / "outputs/reconstruction").resolve()
    run = create_run(root, config["name"], config, provenance, resume)
    timing = TrainingTiming(
        run / "performance.jsonl", config["device"], config.get("profiling", {})
    )
    write_json(run / "data_summary.json", summary)
    write_json(
        run / "selected_images.json",
        {name: {"records": rows} for name, rows in selected.items()},
    )
    gallery = choose_class_samples(
        {"validation": selected["validation"]},
        "validation",
        config["sample_per_class"],
        config["seed"],
    )[0]
    sample_every = config.get("sample_every_updates", 0)
    preview = (
        preview_rows(
            selected["validation"], config.get("sample_count", 32), config["seed"]
        )
        if sample_every or config.get("initial_validation", "full") == "preview"
        else []
    )
    step, best = (
        restore_state(resume, network, optimizer, config, provenance, extras)
        if resume
        else (0, math.inf)
    )
    if step >= total:
        raise ValueError("Checkpoint already completed configured updates")

    def validation(label):
        with (
            timing.operation("validation_" + label, step),
            preserve_random_state(config["device"]),
            ema.apply(network.decoder) if ema else nullcontext(),
        ):
            print(
                f"Validation {label}: {len(selected['validation'])} images", flush=True
            )
            metrics = assess(
                network,
                selected["validation"],
                prep,
                config,
                perceptual,
                run / f"samples/{label}",
                progress_every=1000,
                sample_indices={row["path"]: i for i, row in enumerate(gallery)},
            )
            write_json(run / f"metrics/{label}.json", metrics)
        return metrics

    original_save_state = save_state
    original_save_preview = save_preview

    def timed_save_state(path, *args, **kwargs):
        with timing.operation("checkpoint_" + path.name, args[3]):
            return original_save_state(path, *args, **kwargs)

    def timed_save_preview(*args, **kwargs):
        with timing.operation("preview", args[5]):
            return original_save_preview(*args, **kwargs)

    started, last_batch = time.perf_counter(), None
    processed_images = 0
    try:
        if not resume:
            if config.get("initial_validation", "full") == "full":
                initial = validation("initial")
                best = initial["balanced_domain_mean"]["pixel_l1"]
                timed_save_state(
                    run / "checkpoints/best.pt",
                    network,
                    optimizer,
                    config,
                    0,
                    provenance,
                    best,
                    extras,
                )
            else:
                timed_save_preview(
                    network,
                    preview,
                    prep,
                    config,
                    run / "samples/initial",
                    0,
                    0,
                    ema,
                )
                # A small preview cannot be compared with full validation scores.
                # First full validation establishes best and creates best.pt.
        write_json(
            run / "status.json",
            {"status": "running", "step": step, "encoder_frozen": True},
        )
        training_seconds, interval_seconds, interval_images, interval_updates = (
            0,
            0,
            0,
            0,
        )
        epoch = step // updates_per_epoch
        while step < total:
            start = (
                (step % updates_per_epoch)
                * config["batch_size"]
                * config["accumulation_steps"]
            )
            sampler = ReconstructionSampler(
                selected["train"],
                config["seed"],
                config.get("balanced_extra_fraction", 0),
                epoch,
                start,
                excluded_classes=training_exclusions(config),
            )
            loader = make_loader(selected["train"], prep, config, True, sampler)
            iterator = iter(loader)
            for local_update in range(step % updates_per_epoch, updates_per_epoch):
                if step >= total:
                    break
                timing.start(step + 1)
                update_started = time.perf_counter()
                remaining = (
                    sampler.epoch_size
                    - local_update * config["batch_size"] * config["accumulation_steps"]
                )
                update_images = min(
                    remaining, config["batch_size"] * config["accumulation_steps"]
                )
                micro_count = math.ceil(update_images / config["batch_size"])
                optimizer.zero_grad(set_to_none=True)
                network.train()
                terms_sum = Counter()
                for _ in range(micro_count):
                    with timing.stage("data_wait", cuda=False):
                        x, ids = next(iterator)
                    last_batch = {
                        "images": x.detach(),
                        "paths": [selected["train"][i]["path"] for i in ids.tolist()],
                    }
                    with timing.stage("transfer"):
                        x = x.to(config["device"], non_blocking=True)
                    with timing.stage("encoder"):
                        with torch.no_grad():
                            latent = network(x, [11], encode_only=True)[0].detach()
                            tau = config.get("noise_tau", 0.0)
                            if tau:
                                # Pinned RAE uses uniform per-image sigma (paper describes half-normal).
                                latent = latent + tau * torch.rand(
                                    (len(x), 1, 1, 1), device=x.device
                                ) * torch.randn_like(latent)
                    with timing.stage("decoder"):
                        y = network.decode_latent(latent, prep.size)
                    with timing.stage("losses"):
                        loss, terms = criterion(x, y)
                    weight = len(x) / update_images
                    with timing.stage("loss_logging_and_checks"):
                        scalar_terms = {"total": loss, **terms}
                        scalars = dict(
                            zip(
                                scalar_terms,
                                torch.stack([v.detach() for v in scalar_terms.values()])
                                .cpu()
                                .tolist(),
                            )
                        )
                        if any(
                            not math.isfinite(v) or abs(v) > config["max_loss"]
                            for v in scalars.values()
                        ):
                            raise FloatingPointError(
                                f"Invalid decoder loss at update {step + 1}: {scalars}"
                            )
                    with timing.stage("backward"):
                        (loss * weight).backward()
                    terms_sum.update({k: v * weight for k, v in scalars.items()})
                    del y, latent, loss, terms
                with timing.stage("gradient_checks_and_clip"):
                    params = [
                        p for p in network.decoder.parameters() if p.requires_grad
                    ]
                    norm = torch.nn.utils.clip_grad_norm_(
                        params,
                        config.get("gradient_clip_norm") or math.inf,
                        error_if_nonfinite=True,
                    )
                    if not torch.isfinite(norm) or not any(
                        p.grad is not None for p in params
                    ):
                        raise FloatingPointError("Invalid/absent decoder gradients")
                    if network.encoder.training or any(
                        p.requires_grad or p.grad is not None
                        for p in network.encoder.parameters()
                    ):
                        raise RuntimeError("Frozen encoder invariant violated")
                used_lr = optimizer.param_groups[0]["lr"]
                with timing.stage("optimizer"):
                    optimizer.step()
                    scheduler.step()
                with timing.stage("ema"):
                    if ema:
                        ema.update(network.decoder)
                step += 1
                timing.finish(step, epoch + 1, update_images, micro_count)
                processed_images += update_images
                update_seconds = time.perf_counter() - update_started
                training_seconds += update_seconds
                interval_seconds += update_seconds
                interval_images += update_images
                interval_updates += 1
                if step == 1 or step % config["log_every"] == 0 or step == total:
                    record = {
                        "epoch": epoch + 1,
                        "step": step,
                        "total_steps": total,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "losses": dict(terms_sum),
                        "lr": used_lr,
                        "next_lr": scheduler.get_last_lr()[0],
                        "gradient_norm": float(norm),
                        "training_seconds": training_seconds,
                        "seconds_per_update": interval_seconds / interval_updates,
                        "training_images_per_second": interval_images
                        / interval_seconds,
                        "images_per_second_including_validation": processed_images
                        / max(time.perf_counter() - started, 1e-9),
                    }
                    print(
                        f"Epoch {epoch + 1}/{config['epochs']} | Step {step}/{total} | "
                        + " ".join(f"{k}={v:.4f}" for k, v in terms_sum.items())
                        + f" | lr={used_lr:.3g} | "
                        + f"{record['seconds_per_update']:.2f} s/update | "
                        + f"{record['training_images_per_second']:.2f} images/s",
                        flush=True,
                    )
                    with (run / "history.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                    write_json(
                        run / "status.json",
                        {"status": "running", "step": step, "epoch": epoch + 1},
                    )
                    interval_seconds, interval_images, interval_updates = 0, 0, 0
                if step % config["save_every_updates"] == 0:
                    timed_save_state(
                        run / "checkpoints/latest.pt",
                        network,
                        optimizer,
                        config,
                        step,
                        provenance,
                        best,
                        extras,
                    )
                    write_json(
                        run / "status.json",
                        {"status": "running", "step": step, "epoch": epoch + 1},
                    )
                full_validation_due = step == total or (
                    local_update + 1 == updates_per_epoch
                    and (epoch + 1) % config["evaluate_every_epochs"] == 0
                )
                if (
                    sample_every
                    and step % sample_every == 0
                    and not full_validation_due
                ):
                    timed_save_preview(
                        network,
                        preview,
                        prep,
                        config,
                        run / f"samples/preview_step_{step:07d}",
                        step,
                        epoch + 1,
                        ema,
                    )
            epoch += 1
            if epoch % config["evaluate_every_epochs"] == 0 or step == total:
                metrics = validation(f"step_{step:07d}")
                value = metrics["balanced_domain_mean"]["pixel_l1"]
                improved = value < best
                best = min(value, best)
                timed_save_state(
                    run / "checkpoints/latest.pt",
                    network,
                    optimizer,
                    config,
                    step,
                    provenance,
                    best,
                    extras,
                )
                if improved:
                    with timing.operation("checkpoint_best_copy", step):
                        clone_checkpoint(
                            run / "checkpoints/latest.pt", run / "checkpoints/best.pt"
                        )
                print("Validation:", json.dumps(metrics["mean"]), flush=True)
        # Evaluate the actual selected export rather than reporting only last weights.
        optimizer.zero_grad(set_to_none=True)
        state = torch.load(
            run / "checkpoints/best.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        network.decoder.load_state_dict(state["modules"]["decoder"])
        if ema:
            ema.load_state_dict(state["training_state"]["ema"])
        final = validation("best")
        write_json(
            run / "metrics.json",
            {
                "best": final,
                "best_step": state["step"],
                "last_step": step,
                "selected_by": "equal-domain validation RGB L1",
                "weights": "EMA" if ema else "live",
                "clinical_validity_verified": False,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(config["device"])
                / 1024**3
                if str(config["device"]).startswith("cuda")
                else None,
            },
        )
        del state
        from src.models.generators.gastronet_rae import publish_decoder

        exported = PROJECT_ROOT / config["export_decoder"]
        with timing.operation("decoder_export", step):
            sha = publish_decoder(exported, run / "checkpoints/best.pt")
        write_json(
            run / "exported_decoder.json", {"path": str(exported), "sha256": sha}
        )
        write_json(run / "status.json", {"status": "completed", "step": step})
    except BaseException as error:
        optimizer.zero_grad(set_to_none=True)
        timed_save_state(
            run / "checkpoints/failure.pt",
            network,
            optimizer,
            config,
            step,
            provenance,
            best,
            extras,
        )
        torch.save(last_batch, run / "failure_batch.pt")
        write_json(
            run / "status.json",
            {
                "status": "failed",
                "step": step,
                "error": str(error),
                "resume_from": "checkpoints/latest.pt only; failure.pt may contain partial batch state",
            },
        )
        raise
    print("Decoder training:", run, flush=True)
    return run
