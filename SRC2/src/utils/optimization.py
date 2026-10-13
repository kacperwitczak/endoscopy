"""Fail-fast contracts for the pinned RAE AdamW and update-based schedulers."""

from src.utils.validation import finite_number


def validate_optimizer_schedule(config, name):
    optimizer, scheduler = config["optimizer"], config["scheduler"]
    if optimizer.get("type", "adamw") != "adamw":
        raise ValueError(f"{name}: only AdamW is supported")
    if finite_number(optimizer["lr"], f"{name}.lr", minimum=0) == 0:
        raise ValueError(f"{name}.lr must be positive")
    finite_number(optimizer.get("weight_decay", 0), f"{name}.weight_decay", minimum=0)
    if finite_number(optimizer.get("eps", 1e-8), f"{name}.eps", minimum=0) == 0:
        raise ValueError(f"{name}.eps must be positive")
    betas = optimizer.get("betas", [0.9, 0.95])
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError(f"{name}.betas must contain two numbers")
    for beta in betas:
        if finite_number(beta, f"{name}.beta", 0, 1) == 1:
            raise ValueError(f"{name}.beta must be below 1")
    if scheduler.get("type") not in ("cosine", "linear"):
        raise ValueError(f"{name}: choose cosine or linear scheduler")
    base = finite_number(scheduler["base_lr"], f"{name}.base_lr", minimum=0)
    if base != optimizer["lr"]:
        raise ValueError(f"{name}: scheduler.base_lr must equal optimizer.lr")
    finite_number(scheduler["final_lr"], f"{name}.final_lr", 0, base)
    warmup = finite_number(
        scheduler["warmup_epochs"], f"{name}.warmup_epochs", minimum=0
    )
    end = finite_number(
        scheduler["decay_end_epoch"], f"{name}.decay_end_epoch", minimum=0
    )
    if end <= warmup:
        raise ValueError(f"{name}: decay_end_epoch must exceed warmup_epochs")
    if not isinstance(scheduler.get("warmup_from_zero", False), bool):
        raise ValueError(f"{name}.warmup_from_zero must be boolean")


def validate_stage1_optimization(config):
    validate_optimizer_schedule(config, "decoder")
