"""Epoch-based training of all restoration methods on the same synthetic pairs."""

from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from benchamarks.shared.experiment import write_json
from benchamarks.shared.manifest import read_manifest

from .config import build_model
from .data import TRAIN_ROLE, VALIDATION_ROLE, PairSampler, SyntheticPairs, collect_pairs, control_degradation_options, seed_for
from .degradation import degrade_control_batch
from .inference import CHECKPOINT_FORMAT, checked_restore, read_checkpoint
from .paths import output_path, sha256
from .validation_ce import prepare_capsule_preview, save_capsule_preview


def make_loader(dataset, training, device, seed, *, sampler):
    return DataLoader(
        dataset,
        batch_size=training["batch_size"],
        sampler=sampler,
        num_workers=training["workers"],
        persistent_workers=training["workers"] > 0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )


@torch.inference_mode()
def validation(model, loader, *, device, steps, seed, sample_count, control_recipe=None):
    model.eval()
    absolute_error = squared_error = pixels = 0
    samples = []
    remaining = sample_count
    for index, (source, target, fields) in enumerate(loader):
        target = target.to(device, non_blocking=True)
        if control_recipe is None:
            source = source.to(device, non_blocking=True)
        else:
            gpu_indices = [target.get_device()] if target.is_cuda else []
            with torch.random.fork_rng(devices=gpu_indices):
                generator = torch.cuda.default_generators[gpu_indices[0]] if gpu_indices else torch.random.default_generator
                generator.manual_seed(seed_for(seed, f"june-validation:{index}"))
                source = degrade_control_batch(target, control_recipe)
        prediction = checked_restore(model, source, steps, seed_for(seed, index))
        error = (prediction - target).mul(0.5).cpu()
        for frame, (top, left, height, width) in zip(error, fields.tolist()):
            field = frame[:, top : top + height, left : left + width]
            absolute_error += field.abs().sum().item()
            squared_error += field.square().sum().item()
            pixels += field.numel()
        if remaining:
            preview = torch.stack((source[:remaining], prediction[:remaining], target[:remaining]), 1)
            samples.append(preview.flatten(0, 1).cpu().add(1).mul(0.5))
            remaining -= len(preview)
    result = {"rgb_l1": absolute_error / pixels, "rgb_mse": squared_error / pixels}
    return result, torch.cat(samples) if samples else None


def save_checkpoint(path, state):
    staging = path.with_suffix(".tmp")
    torch.save(state, staging)
    staging.replace(path)


def run_training(config, *, resume=None, enable_vertical_flip_on_resume=False, resume_output=None):
    training = config["training"]
    device = torch.device(config["device"])
    control_recipe = control_degradation_options(config["data"])
    train_recipe = control_recipe
    probability = training.get("degradation_probability")
    if probability is not None:
        if control_recipe is None or type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError("training.degradation_probability must be in [0, 1] and requires the June recipe")
        train_recipe = replace(control_recipe, probabilities=dict.fromkeys(control_recipe.probabilities, probability))
    if resume_output is not None and resume is None:
        raise ValueError("A separate continuation directory requires a checkpoint")
    drop_last = training.get("drop_last", control_recipe is not None)
    manifest = Path(config["data"]["manifest"])
    if not manifest.is_file():
        raise FileNotFoundError(f"Grouped manifest not found: {manifest}. Use src4 prepare or pass --manifest.")
    manifest_sha256 = sha256(manifest)
    data_seed = config["data"]["seed"]
    manifest_rows = read_manifest(manifest)
    rows = collect_pairs(manifest_rows, config["data"], data_seed)
    if config["data"].get("telea_cache"):
        from .telea_cache import cleaned_pairs

        rows, cache_hash = cleaned_pairs(rows, config["data"], manifest_sha256)
        config = {**config, "data": {**config["data"], "telea_cache_manifest_sha256": cache_hash}}
    fit_groups = {
        role: sorted({row["group_id"] for row in records})
        for role, records in rows.items()
    }
    saved = None
    if resume is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        checkpoint_dir = output_path(
            Path(config["output"]) / config["method"] / f"{stamp}_{uuid4().hex[:8]}"
        )
    else:
        resume = output_path(resume)
        saved = read_checkpoint(resume)
        checkpoint_dir = resume.parent if resume_output is None else output_path(resume_output)
        previous = saved["config"]
        previous_training = {**previous["training"], "epochs": training["epochs"]}
        for key in ("capsule_sample_count", "capsule_frames_per_class"):
            previous_training.pop(key, None)
            if key in training:
                previous_training[key] = training[key]
        if resume_output is not None and probability is not None:
            previous_training["degradation_probability"] = probability
        previous = {**previous, "training": previous_training}
        if enable_vertical_flip_on_resume and config["data"].get("vertical_flip") is True:
            previous["data"] = {**previous["data"], "vertical_flip": True}
        if (
            config != previous or saved["manifest_sha256"] != manifest_sha256
            or saved["fit_groups"] != fit_groups
            or "optimizers" not in saved
            or (training["precision"] == "fp16" and device.type == "cuda" and "scaler" not in saved)
            or saved["epoch"] > training["epochs"]
        ):
            raise ValueError("Resume requires the same experiment and manifest, except for explicit resume overrides")

    precision = training["precision"]
    amp = precision in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda") if amp and precision == "fp16" else None
    step_options = {"scaler": scaler} if scaler is not None else {}
    if amp and precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("This GPU does not support bfloat16, use precision: float32")
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    model = build_model(config, device)
    optimizers = model.configure_optimizers(training)
    provenance = getattr(model, "foundation_provenance", None)
    history, first_epoch, best = [], 1, float("inf")
    if saved is None or resume_output is not None:
        checkpoint_dir.mkdir(parents=True)
    if saved is not None:
        if saved.get("foundation_provenance") != provenance:
            raise ValueError("Frozen foundation differs from the checkpoint")
        model.load_state_dict(saved["model"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][name])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        history, first_epoch = saved["history"], saved["epoch"] + 1
        if resume_output is None:
            best = saved["best"]
        del saved

    train_rows, val_rows = rows[TRAIN_ROLE], rows[VALIDATION_ROLE]
    pairs = SyntheticPairs(train_rows + val_rows, config["data"], data_seed)
    sampler = PairSampler(len(train_rows), len(val_rows), data_seed)
    loader = make_loader(pairs, training, device, data_seed, sampler=sampler)
    capsule_preview = prepare_capsule_preview(manifest_rows, config, checkpoint_dir)
    write_json(checkpoint_dir / "config.json", config)
    print(f"{config['method']}: {len(train_rows)} training frames, "
          f"{len(val_rows)} validation frames\nOutput: {checkpoint_dir}", flush=True)
    for epoch in range(first_epoch, training["epochs"] + 1):
        torch.manual_seed(seed_for(config["seed"], f"model:{epoch}"))
        sampler.epoch = epoch
        totals = {}
        seen = 0
        model.train()
        for source, target, _ in loader:
            if drop_last and len(target) < training["batch_size"]:
                continue
            target = target.to(device, non_blocking=True)
            if train_recipe is None:
                source = source.to(device, non_blocking=True)
            else:
                source = degrade_control_batch(target, train_recipe)
            with (torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False) if amp else nullcontext()):
                metrics = model.training_step(
                    source, target, optimizers, grad_clip=training["grad_clip"], **step_options,
                )
            if scaler is not None:
                scaler.update()
            seen += len(source)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value * len(source)
        if not seen:
            raise ValueError("The training split needs at least one complete training batch")
        train_scores = {name: value / seen for name, value in totals.items()}
        sampler.epoch = None
        val_scores, previews = validation(
            model, loader, device=device, steps=config["sampling"]["steps"],
            seed=data_seed, sample_count=training["sample_count"],
            control_recipe=control_recipe,
        )
        history.append({"epoch": epoch, "train": train_scores, "validation": val_scores})
        improved = val_scores["rgb_l1"] < best
        if improved:
            best = val_scores["rgb_l1"]
        state = {
            "format": CHECKPOINT_FORMAT, "config": config, "model": model.state_dict(),
            "epoch": epoch, "best": best, "history": history,
            "manifest_sha256": manifest_sha256, "fit_groups": fit_groups,
            "foundation_provenance": provenance,
        }
        if improved:
            save_checkpoint(checkpoint_dir / "best.pt", state)
        state["optimizers"] = {name: optimizer.state_dict() for name, optimizer in optimizers.items()}
        if scaler is not None:
            state["scaler"] = scaler.state_dict()
        save_checkpoint(checkpoint_dir / "latest.pt", state)
        write_json(checkpoint_dir / "history.json", history)
        if previews is not None:
            save_image(previews, checkpoint_dir / f"validation_{epoch:04d}.png", nrow=3)
        save_capsule_preview(model, capsule_preview, config, device, checkpoint_dir, epoch)
        print(f"Epoch {epoch}/{training['epochs']}, "
              f"loss {train_scores['loss']:.6f}, validation RGB L1 {val_scores['rgb_l1']:.6f}",
              flush=True)
    return checkpoint_dir
