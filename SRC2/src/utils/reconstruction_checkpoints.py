"""Resumable decoder-training checkpoints, distinct from exported decoder weights."""

import random

import numpy as np
import torch


def save_state(
    path, network, optimizer, config, step, provenance, best, training_state=None
):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format": "dino_reconstruction_v1",
        "config": config,
        "step": step,
        "best_validation_l1": best,
        "provenance": provenance,
        "modules": {
            name: getattr(network, name).state_dict()
            for name in getattr(
                network, "trainable_module_names", ("adapter", "decoder", "to_rgb")
            )
        },
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
    }
    state["python_rng"] = random.getstate()
    state["numpy_rng"] = np.random.get_state()
    if training_state is not None:
        state["training_state"] = {
            key: value.state_dict() for key, value in training_state.items()
        }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_state(path, network, optimizer, config, provenance, training_state=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != "dino_reconstruction_v1" or state["config"] != config:
        raise ValueError("Reconstruction checkpoint format or configuration differs")
    if state["provenance"] != provenance:
        raise ValueError(
            "Reconstruction source, encoder weights or selected images changed"
        )
    for name, weights in state["modules"].items():
        getattr(network, name).load_state_dict(weights)
    optimizer.load_state_dict(state["optimizer"])
    if training_state is not None:
        if set(state.get("training_state", {})) != set(training_state):
            raise ValueError("Reconstruction training state differs")
        for key, value in training_state.items():
            value.load_state_dict(state["training_state"][key])
    torch.set_rng_state(state["rng"])
    if "python_rng" in state:
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], state["best_validation_l1"]
