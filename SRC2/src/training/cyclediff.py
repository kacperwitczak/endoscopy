"""Independent latent-only CycleDiff training; RAE is never optimized here."""

import json
import math
import time
from contextlib import contextmanager, nullcontext

import torch

from src.losses.cyclediff import discriminator_objective, generator_objective
from src.models.cyclediff_process import time_shift
from src.utils.config import PROJECT_ROOT, write_json
from src.utils.cycle_state import CycleEMA, export_cycle, restore_cycle, save_cycle


def autocast(config, device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda") and config["precision"] == "bf16"
        else nullcontext()
    )


class CycleEngine:
    def __init__(self, networks, config):
        self.networks, self.config = networks, config
        self.device = next(networks.parameters()).device
        self.step = self.phase_step = 0
        self.phase = None
        self.optimizers, self.schedulers = {}, {}
        self.ema = CycleEMA(networks, config["ema_decay"], config["ema_copy_updates"])

    def set_phase(self, phase):
        if phase == self.phase:
            return
        if phase not in ("pretrain", "joint"):
            raise ValueError("Unknown CycleDiff phase")
        self.phase, self.phase_step = phase, 0
        o = self.config["optimizer"]
        lr = o["diffusion_lr"] if phase == "pretrain" else o["joint_diffusion_lr"]
        self.optimizers = {
            name: torch.optim.AdamW(
                getattr(self.networks, name).parameters(),
                lr=lr,
                betas=(0.9, 0.95),
                weight_decay=0,
            )
            for name in ("ce", "endo")
        }
        if phase == "joint":
            self.optimizers.update(
                translators=torch.optim.Adam(
                    list(self.networks.forward_translator.parameters())
                    + list(self.networks.reverse_translator.parameters()),
                    lr=o["translator_lr"],
                    betas=(0.5, 0.999),
                ),
                discriminators=torch.optim.Adam(
                    list(self.networks.disc_ce.parameters())
                    + list(self.networks.disc_endo.parameters()),
                    lr=o["discriminator_lr"],
                    betas=(0.5, 0.999),
                ),
            )
        length = self.config[phase + "_updates"]
        warmup = min(self.config["warmup_updates"], max(1, length // 10))

        def schedule(index):
            if index < warmup:
                return (index + 1) / warmup
            progress = min(1, (index - warmup) / max(1, length - warmup))
            return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

        self.schedulers = {
            name: torch.optim.lr_scheduler.LambdaLR(opt, schedule)
            for name, opt in self.optimizers.items()
        }

    def update(self, batch_provider):
        joint = self.phase == "joint"
        self.networks.train()
        accumulation = self.config["accumulation_steps"]
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)
        total_losses = {}
        profile = self.config.get("profiling", {})
        measured = profile.get("enabled", False) and (
            self.step < profile.get("warmup_updates", 3)
            or (self.step + 1) % profile.get("every_updates", 50) == 0
        )
        stages = {}

        @contextmanager
        def stage(name):
            if measured and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            yield
            if measured and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            stages[name] = stages.get(name, 0) + time.perf_counter() - start

        for micro in range(accumulation):
            with stage("data_transfer"):
                a, b = (v.to(self.device) for v in batch_provider(self.step, micro))
                t = torch.rand(len(a), device=self.device)
                if self.config["diffusion"]["shifted"]:
                    t = time_shift(t, a[0].numel())
                epsilon = self.config["diffusion"]["time_epsilon"]
                t = t.clamp(epsilon, 1 - epsilon)
                noise_a, noise_b = torch.randn_like(a), torch.randn_like(b)
            for disc in (self.networks.disc_ce, self.networks.disc_endo):
                disc.requires_grad_(False)
            with (
                stage("generator_forward_backward"),
                autocast(self.config, self.device),
            ):
                total, losses, detached = generator_objective(
                    self.networks,
                    a,
                    b,
                    t,
                    noise_a,
                    noise_b,
                    self.config["losses"],
                    joint,
                )
                if not bool(torch.isfinite(total)):
                    raise FloatingPointError("Nonfinite CycleDiff generator loss")
                (total / accumulation).backward()
            losses["generator_total"] = total
            if joint:
                for disc in (self.networks.disc_ce, self.networks.disc_endo):
                    disc.requires_grad_(True)
                with (
                    stage("discriminator_forward_backward"),
                    autocast(self.config, self.device),
                ):
                    disc_total, disc_losses = discriminator_objective(
                        self.networks, detached, self.config["losses"]
                    )
                    if not bool(torch.isfinite(disc_total)):
                        raise FloatingPointError(
                            "Nonfinite CycleDiff discriminator loss"
                        )
                    (disc_total / accumulation).backward()
                losses.update(disc_losses)
                losses["discriminator_total"] = disc_total
            for key, value in losses.items():
                total_losses[key] = (
                    total_losses.get(key, 0) + float(value.detach()) / accumulation
                )
        norms = {}
        with stage("gradient_checks"):
            for name, opt in self.optimizers.items():
                parameters = [
                    p
                    for group in opt.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
                norms[name] = float(
                    torch.nn.utils.clip_grad_norm_(
                        parameters,
                        self.config["gradient_clip_norm"],
                        error_if_nonfinite=True,
                    )
                )
        # All gradients are validated BEFORE any optimizer commits its update.
        with stage("optimizer"):
            for opt in self.optimizers.values():
                opt.step()
            for scheduler in self.schedulers.values():
                scheduler.step()
        with stage("ema"):
            self.ema.update(self.networks, joint)
        self.step += 1
        self.phase_step += 1
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)
        return total_losses, norms, stages if measured else None


def initialize_joint(path, networks, ema, config, provenance):
    """Explicit warm start from an early or completed pretrain, not exact resume."""
    from pathlib import Path

    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if (
        state.get("format") != "cyclediff_v1"
        or state.get("phase") != "pretrain"
        or state.get("phase_step", 0) < 1
    ):
        raise ValueError("Joint initialization requires a trained pretrain checkpoint")
    # Initialization starts a new experiment and may use updated training code.
    # Preview settings and disabling EMA may change for the new experiment.
    # Architecture, data, environment and optimizer recipe remain checked.
    ignored = {
        "run_phase",
        "sample_count",
        "sample_per_class",
        "sample_every",
        "ema_decay",
    }
    if config["ema_decay"] not in (0, state["config"]["ema_decay"]):
        raise ValueError(
            "Joint initialization may disable EMA but cannot change its decay"
        )
    old_config = {k: v for k, v in state["config"].items() if k not in ignored}
    new_config = {k: v for k, v in config.items() if k not in ignored}
    old_provenance = {
        k: v for k, v in state["provenance"].items() if k != "source_digest"
    }
    new_provenance = {k: v for k, v in provenance.items() if k != "source_digest"}
    if old_config != new_config or old_provenance != new_provenance:
        raise ValueError("Pretrain configuration/data/foundation/environment differs")
    networks.load_state_dict(state["networks"], strict=True)
    if ema.modules:
        ema.load_state_dict(state["ema"])
    return {
        "checkpoint": str(Path(path).resolve()),
        "pretrain_updates_completed": state["phase_step"],
        "pretrain_updates_planned": state["config"]["pretrain_updates"],
        "source_code_digest": state["provenance"].get("source_digest"),
        "target_code_digest": provenance.get("source_digest"),
        "optimizer_reset": True,
        "ema_disabled": not bool(ema.modules),
    }


def run_cycle(config, phase="all", resume=None, initialize=None, steps=None):
    from src.data.cycle_latents import LatentCache
    from src.evaluation.cyclediff import latent_validation, preview_cycle
    from src.models.cyclediff import CycleNetworks
    from src.utils.artifacts import create_run
    from src.utils.cycle_config import validate_cycle_config
    from src.utils.cycle_state import cycle_provenance
    from src.utils.seed import seed_everything

    validate_cycle_config(config)
    if resume and initialize:
        raise ValueError("--resume and --initialize are mutually exclusive")
    if initialize and phase != "joint":
        raise ValueError("--initialize starts a new joint-only run; use --phase joint")
    config = {**config, "run_phase": phase}
    if phase not in ("all", "pretrain", "joint"):
        raise ValueError("Unknown CycleDiff training phase")
    if phase == "joint" and not (resume or initialize):
        raise ValueError(
            "Joint-only training requires --initialize <pretrain checkpoint> or --resume"
        )
    seed_everything(config["seed"])
    cache = LatentCache(config)
    try:
        provenance = cycle_provenance(config, cache)
        networks = CycleNetworks(config).to(config["device"])
        engine = CycleEngine(networks, config)
        best = {"pretrain": float("inf"), "joint": float("inf")}
        initialization = None
        if initialize:
            initialization = initialize_joint(
                initialize, networks, engine.ema, config, provenance
            )
        if resume:
            best = restore_cycle(resume, engine, config, provenance)
        else:
            engine.set_phase("joint" if phase == "joint" else "pretrain")
        run = create_run(
            PROJECT_ROOT / "outputs/cyclediff",
            config["name"],
            config,
            provenance,
            resume,
        )
        if initialization:
            write_json(run / "initialization.json", initialization)
            print(json.dumps({"joint_initialization": initialization}), flush=True)
        write_json(
            run / "data_summary.json",
            {
                "counts": cache.manifest["counts"],
                "policy": cache.manifest.get("policy"),
                "test_used": False,
            },
        )
        total = (
            config["pretrain_updates"] + config["joint_updates"]
            if phase == "all"
            else config[phase + "_updates"]
        )
        stop = min(total, engine.step + steps) if steps is not None else total
        if steps is not None and steps < 1:
            raise ValueError("--steps must be positive")
        foundation = None
        training_seconds = 0.0

        def status(stage):
            write_json(
                run / "status.json",
                {
                    "status": "running",
                    "stage": stage,
                    "phase": engine.phase,
                    "step": engine.step,
                    "phase_step": engine.phase_step,
                    "total_steps": total,
                },
            )

        def operation(name, function):
            status(name)
            start = time.perf_counter()
            result = function()
            with (run / "performance.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "kind": "operation",
                            "operation": name,
                            "step": engine.step,
                            "seconds": time.perf_counter() - start,
                        }
                    )
                    + "\n"
                )
            return result

        try:
            while engine.step < stop:
                if phase == "all" and engine.step >= config["pretrain_updates"]:
                    engine.set_phase("joint")
                status("training")
                start = time.perf_counter()
                losses, norms, stages = engine.update(
                    lambda step, micro: cache.training_batch(
                        config["seed"], step, micro, config["batch_size"]
                    )
                )
                elapsed = time.perf_counter() - start
                training_seconds += elapsed
                if stages is not None:
                    with (run / "performance.jsonl").open(
                        "a", encoding="utf-8"
                    ) as stream:
                        stream.write(
                            json.dumps(
                                {
                                    "kind": "update_profile",
                                    "step": engine.step,
                                    "phase": engine.phase,
                                    "stages_seconds": stages,
                                    "images_per_domain": config["batch_size"]
                                    * config["accumulation_steps"],
                                    "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(
                                        engine.device
                                    )
                                    / 1024**3
                                    if engine.device.type == "cuda"
                                    else None,
                                }
                            )
                            + "\n"
                        )
                if engine.step == 1 or engine.step % config["log_every"] == 0:
                    from datetime import datetime, timezone

                    row = {
                        "step": engine.step,
                        "phase": engine.phase,
                        "phase_step": engine.phase_step,
                        "total_steps": total,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "losses": losses,
                        "gradient_norms": norms,
                        "seconds_per_update": elapsed,
                        "training_images_per_second": 2
                        * config["batch_size"]
                        * config["accumulation_steps"]
                        / elapsed,
                        "training_seconds": training_seconds,
                        "next_lr": {
                            n: opt.param_groups[0]["lr"]
                            for n, opt in engine.optimizers.items()
                        },
                    }
                    with (run / "history.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                boundary = engine.phase_step == config[engine.phase + "_updates"]
                if engine.step % config["validation_every"] == 0 or boundary:
                    with engine.ema.apply(networks):
                        metrics = operation(
                            "validation",
                            lambda: latent_validation(
                                networks, cache, config, engine.phase
                            ),
                        )
                    write_json(
                        run / "metrics" / f"step_{engine.step:07d}.json", metrics
                    )
                    if metrics["score"] < best[engine.phase]:
                        best[engine.phase] = metrics["score"]
                        operation(
                            "checkpoint_best",
                            lambda: save_cycle(
                                run / "checkpoints/best.pt",
                                engine,
                                config,
                                provenance,
                                best,
                            ),
                        )
                        operation(
                            "export_best",
                            lambda: export_cycle(
                                run / "inference/best.pt", engine, config, provenance
                            ),
                        )
                if engine.step % config["sample_every"] == 0 or boundary:
                    foundation = operation(
                        "preview",
                        lambda: preview_cycle(
                            networks,
                            engine.ema,
                            cache,
                            config,
                            run / "samples" / f"step_{engine.step:07d}",
                            foundation,
                            joint=engine.phase == "joint",
                        ),
                    )
                if (
                    engine.step % config["save_every"] == 0
                    or boundary
                    or engine.step == stop
                ):
                    operation(
                        "checkpoint_latest",
                        lambda: save_cycle(
                            run / "checkpoints/latest.pt",
                            engine,
                            config,
                            provenance,
                            best,
                        ),
                    )
                if boundary and engine.phase == "pretrain":
                    operation(
                        "checkpoint_pretrain",
                        lambda: save_cycle(
                            run / "checkpoints/pretrain.pt",
                            engine,
                            config,
                            provenance,
                            best,
                        ),
                    )
            write_json(
                run / "status.json",
                {
                    "status": "completed"
                    if engine.step == total
                    else "stopped_at_limit",
                    "step": engine.step,
                    "phase": engine.phase,
                    "total_steps": total,
                },
            )
        except BaseException as error:
            for opt in engine.optimizers.values():
                opt.zero_grad(set_to_none=True)
            save_cycle(
                run / "checkpoints/interrupted.pt", engine, config, provenance, best
            )
            write_json(
                run / "status.json",
                {
                    "status": "interrupted"
                    if isinstance(error, KeyboardInterrupt)
                    else "failed",
                    "step": engine.step,
                    "phase": engine.phase,
                    "error": repr(error),
                },
            )
            raise
        return run
    finally:
        cache.close()
