"""Validated streaming reconstruction selection and bounded-memory loaders."""

import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.preprocessing import PreprocessConfig
from src.data.reconstruction import (
    ReconstructionDataset,
    ReconstructionSampler,
    coverage,
)
from src.data.sampling import choose_class_samples
from src.data.splits import validate_splits
from src.data.training_selection import apply_train_selection
from src.losses.reconstruction import validate_reconstruction_weights
from src.models.generators.factory import validate_generator_spec
from src.utils.config import PROJECT_ROOT
from src.utils.seed import seed_worker
from src.utils.validation import finite_number, integer


def select_data(config):
    validate_generator_spec(config["generator"])
    augmentation = config.get("augmentation", {})
    if (
        not isinstance(augmentation, dict)
        or set(augmentation) - {"vertical_flip"}
        or not isinstance(augmentation.get("vertical_flip", False), bool)
    ):
        raise ValueError("augmentation.vertical_flip must be boolean")
    if config["generator"]["type"] != "gastronet_rae":
        raise ValueError("Streaming stage 1 requires the GastroNet RAE generator")
    for key in (
        "epochs",
        "batch_size",
        "accumulation_steps",
        "evaluate_every_epochs",
        "log_every",
        "save_every_updates",
        "sample_per_class",
    ):
        integer(config.get(key), key)
    integer(config.get("workers", 0), "workers", minimum=0)
    integer(config.get("sample_every_updates", 0), "sample_every_updates", minimum=0)
    integer(config.get("sample_count", 32), "sample_count")
    profiling = config.get("profiling", {})
    if not isinstance(profiling, dict) or not isinstance(
        profiling.get("enabled", False), bool
    ):
        raise ValueError("profiling.enabled must be boolean")
    integer(profiling.get("every_updates", 50), "profiling.every_updates")
    integer(profiling.get("warmup_updates", 3), "profiling.warmup_updates", minimum=0)
    if config.get("initial_validation", "full") not in ("full", "preview"):
        raise ValueError("initial_validation must be full or preview")
    integer(config["seed"], "seed", minimum=0)
    if config.get("steps") is not None:
        integer(config["steps"], "steps")
    finite_number(
        config.get("balanced_extra_fraction", 0), "balanced_extra_fraction", 0, 1
    )
    finite_number(config.get("noise_tau", 0), "noise_tau", minimum=0)
    if finite_number(config.get("ema_decay", 0), "ema_decay", 0, 1) == 1:
        raise ValueError("ema_decay must be below 1")
    if (
        not isinstance(config.get("name"), str)
        or not config["name"]
        or Path(config["name"]).name != config["name"]
    ):
        raise ValueError("Run name must be one path component")
    if config.get("gradient_clip_norm") is not None:
        if (
            finite_number(config["gradient_clip_norm"], "gradient_clip_norm", minimum=0)
            == 0
        ):
            raise ValueError("gradient_clip_norm must be positive or null")
    if finite_number(config.get("max_loss"), "max_loss", minimum=0) == 0:
        raise ValueError("max_loss must be positive")
    from src.utils.optimization import validate_stage1_optimization

    validate_stage1_optimization(config)
    validate_reconstruction_weights(config["losses"])
    prep = PreprocessConfig(**config["preprocessing"])
    if prep.geometry == "rae" and (
        prep.size != config["generator"].get("encoder_size", 336) // 14 * 16
        or config["generator"].get("input_resize", "bilinear") != "bicubic"
    ):
        raise ValueError(
            "Official RAE geometry requires bicubic encoder resize and native decoder output matching the target"
        )
    manifest = json.loads((PROJECT_ROOT / config["splits"]).read_text(encoding="utf-8"))
    validate_splits(manifest["splits"])
    selected = {
        name: list(manifest["splits"][name]) for name in ("train", "validation")
    }
    selected["train"], selection_info = apply_train_selection(selected["train"], config)
    for name in selected:
        cap = config.get(f"{name}_per_class")
        if cap is not None:
            selected[name] = choose_class_samples(selected, name, cap, config["seed"])[
                0
            ]
        if not selected[name] or {r["domain"] for r in selected[name]} != {
            "CE",
            "ENDO",
        }:
            raise ValueError("Both domains are required in train and validation")
    export = (PROJECT_ROOT / config["export_decoder"]).resolve()
    initializer = config["generator"].get("decoder_checkpoint")
    if not export.is_relative_to(PROJECT_ROOT.resolve()) or (
        initializer and export == (PROJECT_ROOT / initializer).resolve()
    ):
        raise ValueError("Export must stay in SRC2 and differ from initializer")
    sampler = ReconstructionSampler(
        selected["train"],
        config["seed"],
        config.get("balanced_extra_fraction", 0),
        excluded_classes=training_exclusions(config),
    )
    updates = math.ceil(
        sampler.epoch_size / (config["batch_size"] * config["accumulation_steps"])
    )
    summary = {
        "counts": {
            n: dict(Counter(r["domain"] for r in rows)) for n, rows in selected.items()
        },
        "class_coverage": coverage(selected),
        "policy": manifest.get("policy"),
        "train_selection": selection_info,
        "epoch_images": sampler.epoch_size,
        "updates_per_epoch": updates,
        "effective_batch_size": config["batch_size"] * config["accumulation_steps"],
        "total_updates": min(
            config.get("steps") or updates * config["epochs"],
            updates * config["epochs"],
        ),
        "test_used": False,
        "all_train_images_used": config.get("train_per_class") is None
        and selection_info is None,
    }
    if config.get("preprocessed_cache"):
        from src.data.reconstruction_cache import ReconstructionCache

        cache = ReconstructionCache(
            config["preprocessed_cache"],
            selected["train"] + selected["validation"],
            prep,
        )
        summary["preprocessed_cache"] = cache.provenance
    return prep, manifest, selected, summary


def training_exclusions(config):
    return [
        ("CE", label) for label in config.get("train_selection", {}).get("caps", {})
    ]


def make_loader(records, prep, config, training=False, sampler=None):
    workers = config.get("workers", 0)
    cache = None
    if config.get("preprocessed_cache"):
        from src.data.reconstruction_cache import ReconstructionCache

        cache = ReconstructionCache(config["preprocessed_cache"], records, prep)
    return DataLoader(
        ReconstructionDataset(
            records,
            prep,
            config["seed"],
            training,
            cache,
            vertical_flip=config.get("augmentation", {}).get("vertical_flip", False),
        ),
        batch_size=config["batch_size"],
        sampler=sampler,
        num_workers=workers,
        pin_memory=str(config["device"]).startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(config["seed"]),
        persistent_workers=False,
        **({"prefetch_factor": 2} if workers else {}),
    )
