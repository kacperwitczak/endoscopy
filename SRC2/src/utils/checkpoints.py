"""Epoch-boundary state includes all networks, optimizers, schedulers, pools and RNG."""

import os
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch


def unwrap(network):
    return network.module if hasattr(network, "module") else network


def clone_checkpoint(source, destination):
    """Atomically retain an immutable checkpoint, sharing disk space when possible.

    Writers must replace checkpoint files atomically instead of modifying them
    in place, so a later latest.pt never changes best.pt or an epoch snapshot.
    """
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, model, config, epoch, step, loader_rng=None, provenance=None):
    state = {
        "format_version": 1,
        "config": config,
        "epoch": epoch,
        "step": step,
        "networks": {
            n: unwrap(getattr(model, "net" + n)).state_dict() for n in model.model_names
        },
        "optimizers": [o.state_dict() for o in model.optimizers],
        "schedulers": [s.state_dict() for s in model.schedulers],
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        },
        "loader_rng": loader_rng.get_state() if loader_rng is not None else None,
        "provenance": provenance,
        "pools": {
            n: getattr(model, n).__dict__
            for n in ("fake_A_pool", "fake_B_pool")
            if hasattr(model, n)
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_checkpoint(path):
    # Only pipeline-created, trusted local checkpoints; pickle also stores RNG/pools.
    return torch.load(
        path, map_location="cpu", weights_only=False, mmap=zipfile.is_zipfile(path)
    )


def restore_checkpoint(state, model, loader_rng=None):
    for name, weights in state["networks"].items():
        unwrap(getattr(model, "net" + name)).load_state_dict(weights)
    if len(model.optimizers) != len(state["optimizers"]):
        raise ValueError("Optimizer count changed")
    if len(model.schedulers) != len(state["schedulers"]):
        raise ValueError("Scheduler count changed")
    for optimizer, saved in zip(model.optimizers, state["optimizers"]):
        optimizer.load_state_dict(saved)
    for scheduler, saved in zip(model.schedulers, state["schedulers"]):
        scheduler.load_state_dict(saved)
    for name, values in state.get("pools", {}).items():
        values = dict(values)
        if "images" in values:
            values["images"] = [x.to(model.device) for x in values["images"]]
        getattr(model, name).__dict__.update(values)
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    if loader_rng is not None and state["loader_rng"] is not None:
        loader_rng.set_state(state["loader_rng"])
