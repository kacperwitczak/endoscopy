import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.datasets import UnpairedDataset, collate_unpaired
from src.data.preprocessing import PreprocessConfig
from src.data.splits import validate_splits
from src.data.training_selection import apply_train_selection
from src.models.upstream import author_batch, build_model, initialize
from src.training.guards import current_losses, install_guards
from src.training.previews import prepare_preview, validation
from src.utils.artifacts import create_run
from src.utils.checkpoints import (
    clone_checkpoint,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from src.utils.config import PROJECT_ROOT, digest, write_json
from src.utils.files import file_hash
from src.utils.logging import TrainingHistory
from src.utils.provenance import snapshot_environment
from src.utils.seed import loader_generator, seed_everything, seed_worker
from src.utils.validation import finite_number, integer


def train(config, resume=None):
    for key in ("batch_size", "epochs", "sample_every"):
        integer(config[key], key)
    integer(config["workers"], "workers", minimum=0)
    integer(config["seed"], "seed", minimum=0)
    finite_number(config["max_loss"], "max_loss", minimum=0)
    if config["max_loss"] == 0:
        raise ValueError("max_loss must be positive")
    development = config.get("development_only", False)
    pilot = config.get("exploratory_only", False)
    sample_every_steps = config.get("sample_every_steps", 0)
    sample_count = config.get("sample_count", 32)
    validation_batch_size = config.get(
        "validation_batch_size", min(config["batch_size"], 8)
    )
    if (
        isinstance(sample_every_steps, bool)
        or not isinstance(sample_every_steps, int)
        or sample_every_steps < 0
    ):
        raise ValueError(
            "sample_every_steps must be a nonnegative integer; 0 disables step previews"
        )
    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count <= 0
    ):
        raise ValueError("sample_count must be a positive integer")
    if (
        isinstance(validation_batch_size, bool)
        or not isinstance(validation_batch_size, int)
        or validation_batch_size < 1
    ):
        raise ValueError("validation_batch_size must be a positive integer")
    if (
        config.get("upstream", {}).get("batch_size", config["batch_size"])
        != config["batch_size"]
    ):
        raise ValueError(
            "batch_size and upstream.batch_size must match: PatchNCE groups features by this value"
        )
    if pilot and development:
        raise ValueError("Exploratory real-data and synthetic modes are separate")
    gate = (
        json.loads(
            (PROJECT_ROOT / "data/protocol/data_gate.json").read_text(encoding="utf-8")
        )
        if not (development or pilot)
        else None
    )
    if gate and not gate["ready_for_training"]:
        raise RuntimeError(f"Data gate blocked: {gate['reason']}")
    saved_splits = json.loads(
        (PROJECT_ROOT / config["splits"]).read_text(encoding="utf-8")
    )
    splits = saved_splits["splits"]
    validate_splits(splits)
    if pilot:
        if (
            saved_splits.get("purpose") != "exploratory_train_only"
            or splits.get("validation")
            or splits.get("test")
        ):
            raise ValueError(
                "Exploratory pilot requires a train-only manifest, without held-out claims"
            )
    elif development:
        synthetic_root = PROJECT_ROOT / "outputs/smoke/synthetic"
        if saved_splits.get("purpose") != "synthetic_integration_test" or any(
            not r.get("synthetic")
            or not Path(r["path"]).resolve().is_relative_to(synthetic_root)
            for rows in splits.values()
            for r in rows
        ):
            raise ValueError(
                "Development runs allow only declared synthetic fixtures inside outputs/smoke/synthetic"
            )
    elif digest(splits) != gate["split_digest"]:
        raise ValueError("Split file differs from reviewed data gate")
    preprocessing = PreprocessConfig(**config["preprocessing"])
    if preprocessing.size != 256 and not config.get("resolution_study"):
        raise ValueError("512 is reserved for a separate resolution study")
    seed_everything(config["seed"])
    rng = loader_generator(config["seed"])
    train_records, selection_info = apply_train_selection(splits["train"], config)
    dataset = UnpairedDataset(train_records, preprocessing)
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        num_workers=config["workers"],
        shuffle=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=rng,
        collate_fn=collate_unpaired,
        pin_memory=config.get(
            "pin_memory", torch.device(config["device"]).type == "cuda"
        ),
    )
    if not len(loader):
        raise ValueError("Training set smaller than batch size")
    # Fail-fast compatibility gate is a separate manual review of domain confounders.
    review_path = PROJECT_ROOT / "data/protocol/domain_review.json"
    if not (development or pilot) and (
        not review_path.exists()
        or not json.loads(review_path.read_text(encoding="utf-8")).get(
            "approved_for_training"
        )
    ):
        raise RuntimeError(
            "Domain compatibility review required; review data/protocol/domain_review.json"
        )
    state = read_checkpoint(resume) if resume else None
    if state and state["config"] != config:
        raise ValueError("Resume config differs from checkpoint")
    output_root = (
        "outputs/pilots"
        if pilot
        else ("outputs/smoke/trainer" if development else "outputs/experiments")
    )
    provenance = snapshot_environment(config, saved_splits)
    provenance["data_policy"] = saved_splits.get("policy")
    provenance["train_selection"] = selection_info
    if state and state.get("provenance", {}).get("train_selection") != selection_info:
        raise ValueError("Resume train selection differs from checkpoint")
    if (
        state
        and state.get("provenance", {}).get("split_digest")
        != provenance["split_digest"]
    ):
        raise ValueError("Resume split differs from checkpoint")
    if (
        state
        and state.get("provenance", {}).get("source_digest")
        != provenance["source_digest"]
    ):
        raise ValueError(
            "Resume source differs from checkpoint; retain the recorded code version"
        )
    if (
        state
        and state.get("provenance", {}).get("feature_encoder_sha256")
        != provenance["feature_encoder_sha256"]
    ):
        raise ValueError("Frozen feature encoder changed since checkpoint")
    if (
        state
        and state.get("provenance", {}).get("generator_encoder")
        != provenance["generator_encoder"]
    ):
        raise ValueError(
            "Frozen generator encoder or DINO source lock changed since checkpoint"
        )
    if not development:
        # Verify source bytes against the audit before any optimizer is initialized.
        for rows in splits.values():
            for row in rows:
                if (
                    not row.get("file_sha256")
                    or file_hash(row["path"]) != row["file_sha256"]
                ):
                    raise ValueError(
                        f"Source differs from audited manifest: {row['path']}"
                    )
    run = create_run(
        PROJECT_ROOT / output_root,
        f"{config['name']}_seed{config['seed']}",
        config,
        provenance,
        resume,
    )
    write_json(
        run / "data_selection.json",
        {
            "train_selection": selection_info,
            "training_images": len(train_records),
            "domain_counts": {
                domain: sum(r["domain"] == domain for r in train_records)
                for domain in ("CE", "ENDO")
            },
            "sampling": "Independent random draws with replacement per domain; caps bound the unique training pool, not draws per epoch",
            "held_out_splits_changed": False,
        },
    )
    history_writer = TrainingHistory(
        run / "history.jsonl", config.get("history_every", 100)
    )
    if saved_splits.get("policy"):
        write_json(run / "data_policy.json", saved_splits["policy"])
    model = build_model(config, config["device"])
    initial = author_batch(next(iter(loader)), model.device)
    initialize(model, initial)
    guards = install_guards(model, config["max_loss"])
    step, start, best = 0, 1, math.inf
    if state:
        restore_checkpoint(state, model, rng)
        start, step = state["epoch"] + 1, state["step"]
        if (run / "best.json").exists():
            best = json.loads((run / "best.json").read_text(encoding="utf-8"))[
                "validation_edge_l1"
            ]
    del state
    val_ce = sorted(
        (
            r
            for r in (train_records if pilot else splits["validation"])
            if r["domain"] == "CE"
        ),
        key=lambda r: r["path"],
    )
    fixed = random.Random(config["seed"]).sample(val_ce, min(sample_count, len(val_ce)))
    fixed_prepared = prepare_preview(fixed, preprocessing)
    write_json(
        run / ("fixed_training_preview.json" if pilot else "fixed_validation.json"),
        fixed,
    )
    if pilot:
        write_json(run / "limitations.json", saved_splits["limitations"])
    clinical = not (development or pilot) and not saved_splits.get("policy", {}).get(
        "allow_missing_groups", False
    )
    write_json(
        run / "status.json",
        {
            "status": "running",
            "run_id": run.name,
            "clinical_experiment": clinical,
            "exploratory_only": pilot,
        },
    )
    if pilot and not resume:
        validation(
            model,
            fixed,
            preprocessing,
            run / "samples/epoch_000",
            validation_batch_size,
            fixed_prepared,
        )
    try:
        for epoch in range(start, config["epochs"] + 1):
            epoch_started = time.perf_counter()
            epoch_first_step = step
            data_wait_seconds, optimizer_seconds, step_preview_seconds = 0.0, 0.0, 0.0
            previous_step_end = time.perf_counter()
            for epoch_step, batch in enumerate(loader, start=1):
                compute_started = time.perf_counter()
                data_wait_seconds += compute_started - previous_step_end
                step += 1
                batch = author_batch(batch, model.device)
                model.set_input(batch)
                model.optimize_parameters()
                losses = current_losses(model)
                if any(
                    not math.isfinite(v) or abs(v) > config["max_loss"]
                    for v in losses.values()
                ):
                    raise FloatingPointError(f"Invalid loss at step {step}: {losses}")
                optimizer_seconds += time.perf_counter() - compute_started
                history_writer.record(
                    epoch,
                    step,
                    losses,
                    [o.param_groups[0]["lr"] for o in model.optimizers],
                    epoch_step,
                    len(loader),
                )
                if config.get("log_every", 0) and step % config["log_every"] == 0:
                    elapsed = time.perf_counter() - epoch_started
                    rate = (step - epoch_first_step) / elapsed
                    print(
                        f"epoch {epoch}, step {step}, {rate:.2f} iter/s, {rate * config['batch_size']:.2f} images/domain/s, losses {losses}",
                        flush=True,
                    )
                    write_json(
                        run / "progress.json",
                        {
                            "epoch": epoch,
                            "step": step,
                            "epoch_steps": step - epoch_first_step,
                            "iterations_per_second": rate,
                            "images_per_domain_per_second": rate * config["batch_size"],
                            "batch_size": config["batch_size"],
                            "epoch_training_seconds": elapsed,
                            "data_wait_seconds": data_wait_seconds,
                            "optimizer_seconds": optimizer_seconds,
                            "step_preview_seconds": step_preview_seconds,
                        },
                    )
                if sample_every_steps and step % sample_every_steps == 0:
                    preview_dir = run / "samples" / f"step_{step:06d}"
                    preview_started = time.perf_counter()
                    preview_score = validation(
                        model,
                        fixed,
                        preprocessing,
                        preview_dir,
                        validation_batch_size,
                        fixed_prepared,
                    )
                    preview_seconds = time.perf_counter() - preview_started
                    step_preview_seconds += preview_seconds
                    write_json(
                        preview_dir / "preview.json",
                        {
                            "epoch": epoch,
                            "step": step,
                            "source_split": "train" if pilot else "validation",
                            "sample_count": len(fixed),
                            "fixed_sample_edge_l1": preview_score,
                            "seconds": preview_seconds,
                            "selection_metric": False,
                        },
                    )
                    print(
                        f"saved {len(fixed)} fixed samples: {preview_dir}", flush=True
                    )
                previous_step_end = time.perf_counter()
            training_seconds = time.perf_counter() - epoch_started
            validation_started = time.perf_counter()
            score = validation(
                model,
                fixed if pilot else val_ce,
                preprocessing,
                batch_size=validation_batch_size,
                prepared=fixed_prepared if pilot else None,
            )
            validation_seconds = time.perf_counter() - validation_started
            epoch_preview_started = time.perf_counter()
            if epoch == 1 or epoch % config["sample_every"] == 0:
                validation(
                    model,
                    fixed,
                    preprocessing,
                    run / "samples" / f"epoch_{epoch:03d}",
                    validation_batch_size,
                    fixed_prepared,
                )
            epoch_preview_seconds = time.perf_counter() - epoch_preview_started
            checkpoint_started = time.perf_counter()
            model.metric = score
            model.update_learning_rate()
            save_checkpoint(
                run / "checkpoints/latest.pt",
                model,
                config,
                epoch,
                step,
                rng,
                provenance,
            )
            if (
                config.get("save_every", 10)
                and epoch % config.get("save_every", 10) == 0
            ):
                clone_checkpoint(
                    run / "checkpoints/latest.pt",
                    run / "checkpoints" / f"epoch_{epoch:03d}.pt",
                )
            if not pilot and score < best:
                best = score
                clone_checkpoint(
                    run / "checkpoints/latest.pt", run / "checkpoints/best.pt"
                )
                write_json(
                    run / "best.json",
                    {
                        "epoch": epoch,
                        "validation_edge_l1": score,
                        "selection_split": "validation",
                        "limitation": "Edge-only selection is a development criterion; review domain similarity and content jointly for final runs",
                    },
                )
            checkpoint_seconds = time.perf_counter() - checkpoint_started
            with (run / "performance.jsonl").open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "steps": step - epoch_first_step,
                            "training_seconds": training_seconds,
                            "iterations_per_second": (step - epoch_first_step)
                            / training_seconds,
                            "images_per_domain_per_second": (step - epoch_first_step)
                            * config["batch_size"]
                            / training_seconds,
                            "data_wait_seconds": data_wait_seconds,
                            "optimizer_seconds": optimizer_seconds,
                            "step_preview_seconds": step_preview_seconds,
                            "validation_seconds": validation_seconds,
                            "epoch_preview_seconds": epoch_preview_seconds,
                            "checkpoint_seconds": checkpoint_seconds,
                            "epoch_wall_seconds": time.perf_counter() - epoch_started,
                        }
                    )
                    + "\n"
                )
            with (
                run / ("training_preview.jsonl" if pilot else "validation.jsonl")
            ).open("a") as handle:
                handle.write(json.dumps({"epoch": epoch, "edge_l1": score}) + "\n")
            label = "training preview" if pilot else "validation"
            print(f"{run.name}: epoch {epoch}, {label} edge L1 {score:.6f}", flush=True)
    except Exception as error:
        failure = run / "failure"
        failure.mkdir(exist_ok=True)
        torch.save(batch, failure / "batch.pt")
        diagnostic_losses = {
            name: str(getattr(model, "loss_" + name, "unavailable"))
            for name in model.loss_names
        }
        write_json(
            failure / "diagnostics.json",
            {
                "epoch": epoch,
                "step": step,
                "error": repr(error),
                "losses": diagnostic_losses,
                "learning_rates": [o.param_groups[0]["lr"] for o in model.optimizers],
            },
        )
        save_checkpoint(
            failure / "invalid_state.pt", model, config, epoch, step, rng, provenance
        )
        write_json(
            run / "status.json",
            {
                "status": "failed",
                "error": repr(error),
                "resume_from": "checkpoints/latest.pt only; invalid_state is diagnostic",
            },
        )
        raise
    finally:
        for hook in guards:
            hook.remove()
    write_json(
        run / "status.json",
        {
            "status": "training_complete",
            "epochs": config["epochs"],
            "step": step,
            "clinical_experiment": clinical,
            "exploratory_only": pilot,
        },
    )
    return run
