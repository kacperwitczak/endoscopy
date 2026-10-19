"""Complete CycleDiff resume state; lightweight inference exports stay separate."""

import importlib.metadata
import platform
import random

import numpy as np
import torch

from src.training.decoder_ema import DecoderEMA
from src.utils.config import PROJECT_ROOT, digest, load_settings
from src.utils.dependencies import verify_repository
from src.utils.files import file_hash
from src.utils.provenance import source_snapshot


def cycle_provenance(config, cache):
    lock = load_settings(PROJECT_ROOT / "cyclediff_source.lock.yaml")
    verify_repository(PROJECT_ROOT / lock["directory"], lock["commit"])
    actual = {}
    for key in ("weights", "decoder_checkpoint"):
        actual[key] = file_hash(PROJECT_ROOT / config["generator"][key])
        if actual[key] != config["generator"][key + "_sha256"]:
            raise ValueError(f"Pinned {key} differs from configuration")
    return {
        "cache": cache.provenance,
        "foundation": actual,
        "cycle_source": lock,
        "rae_lock_sha256": file_hash(PROJECT_ROOT / config["generator"]["assets_lock"]),
        "dinov2_lock_sha256": file_hash(PROJECT_ROOT / "dinov2_source.lock.yaml"),
        "source_digest": digest(source_snapshot(PROJECT_ROOT)),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
        "data_policy": cache.manifest.get("policy"),
        "adaptations": [
            "GastroNet shared RAE",
            "dual-head DiT/DDT",
            "latent structure loss instead of RGB VGG",
            "joint gradients",
            "consistent Euler inversion",
            "dimension-shifted time",
            "spatial-row DCL",
            "all losses use means",
        ],
    }


class CycleEMA:
    def __init__(self, networks, decay, copy_updates):
        self.decay, self.copy_updates = decay, copy_updates
        self.modules = (
            {
                name: DecoderEMA(module, decay)
                for name, module in networks.generators().items()
            }
            if decay
            else {}
        )
        self.updates = {name: 0 for name in self.modules}

    def update(self, networks, joint):
        for name, module in networks.generators().items():
            if name not in self.modules or not joint and "translator" in name:
                continue
            self.updates[name] += 1
            ema = self.modules[name]
            ema.decay = 0 if self.updates[name] <= self.copy_updates else self.decay
            ema.update(module)

    def state_dict(self):
        return {
            "updates": self.updates,
            "weights": {n: m.state_dict() for n, m in self.modules.items()},
        }

    def load_state_dict(self, state):
        if set(state["weights"]) != set(self.modules):
            raise ValueError("EMA modules differ")
        self.updates = dict(state["updates"])
        for name, values in state["weights"].items():
            self.modules[name].load_state_dict(values)

    def apply(self, networks):
        from contextlib import ExitStack

        stack = ExitStack()
        try:
            for name, ema in self.modules.items():
                stack.enter_context(ema.apply(getattr(networks, name)))
        except BaseException:
            stack.close()
            raise
        return stack


def atomic_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_cycle(path, engine, config, provenance, best):
    atomic_save(
        path,
        {
            "format": "cyclediff_v1",
            "config": config,
            "provenance": provenance,
            "networks": engine.networks.state_dict(),
            "phase": engine.phase,
            "step": engine.step,
            "phase_step": engine.phase_step,
            "best": best,
            "optimizers": {n: o.state_dict() for n, o in engine.optimizers.items()},
            "schedulers": {n: s.state_dict() for n, s in engine.schedulers.items()},
            "ema": engine.ema.state_dict(),
            "rng": {
                "torch": torch.get_rng_state(),
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
            },
        },
    )


def restore_cycle(path, engine, config, provenance):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if (
        state.get("format") != "cyclediff_v1"
        or state["config"] != config
        or state["provenance"] != provenance
    ):
        raise ValueError(
            "Cycle checkpoint configuration/code/data/foundation differs; nothing was restored"
        )
    engine.set_phase(state["phase"])
    engine.networks.load_state_dict(state["networks"], strict=True)
    for name, optimizer in engine.optimizers.items():
        optimizer.load_state_dict(state["optimizers"][name])
        engine.schedulers[name].load_state_dict(state["schedulers"][name])
    engine.ema.load_state_dict(state["ema"])
    engine.step, engine.phase_step = state["step"], state["phase_step"]
    torch.set_rng_state(state["rng"]["torch"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state["best"]


def export_cycle(path, engine, config, provenance):
    with engine.ema.apply(engine.networks):
        atomic_save(
            path,
            {
                "format": "cyclediff_inference_v1",
                "config": config,
                "provenance": provenance,
                "phase": engine.phase,
                "step": engine.step,
                "weights": "EMA" if engine.ema.modules else "live",
                "generators": {
                    n: m.state_dict() for n, m in engine.networks.generators().items()
                },
            },
        )
