"""Real-data GPU preflight; warmup and timed steps are separate from training runs."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from src.data.datasets import UnpairedDataset, collate_unpaired
from src.data.preprocessing import PreprocessConfig
from src.data.training_selection import apply_train_selection
from src.models.upstream import author_batch, build_model, initialize
from src.training.guards import current_losses, install_guards
from src.utils.artifacts import create_run
from src.utils.config import PROJECT_ROOT, load_settings, write_json
from src.utils.seed import loader_generator, seed_everything, seed_worker

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    config = load_settings(args.config)
    if "model" not in config:
        from src.training.decoder_profile import measure_decoder

        print(measure_decoder(config, args.steps))
        raise SystemExit(0)
    run = create_run(
        PROJECT_ROOT / "outputs/preflight",
        config["name"],
        config,
        {
            "purpose": "batch memory and throughput diagnostic",
            "timed_steps": args.steps,
        },
    )
    seed_everything(config["seed"])
    records = json.loads((PROJECT_ROOT / config["splits"]).read_text(encoding="utf-8"))[
        "splits"
    ]["train"]
    records, selection_info = apply_train_selection(records, config)
    write_json(run / "data_selection.json", selection_info)
    dataset = UnpairedDataset(records, PreprocessConfig(**config["preprocessing"]))
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["workers"],
        generator=loader_generator(config["seed"]),
        collate_fn=collate_unpaired,
        drop_last=True,
        worker_init_fn=seed_worker,
        pin_memory=config.get("pin_memory", True),
    )
    iterator = iter(loader)
    if not len(loader):
        raise ValueError("Training data smaller than requested batch size")

    def next_batch():
        global iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(loader)
            return next(iterator)

    model = build_model(config, config["device"])
    initialize(model, author_batch(next_batch(), model.device))
    install_guards(model, config["max_loss"])
    for _ in range(2):
        model.set_input(author_batch(next_batch(), model.device))
        model.optimize_parameters()
    cuda = torch.device(config["device"]).type == "cuda"
    if cuda:
        torch.cuda.synchronize(config["device"])
        torch.cuda.reset_peak_memory_stats(config["device"])
    started = time.perf_counter()
    for _ in range(args.steps):
        model.set_input(author_batch(next_batch(), model.device))
        model.optimize_parameters()
    if cuda:
        torch.cuda.synchronize(config["device"])
    elapsed = time.perf_counter() - started
    result = {
        "passed": True,
        "batch_size": config["batch_size"],
        "timed_steps": args.steps,
        "seconds": elapsed,
        "iterations_per_second": args.steps / elapsed,
        "images_per_domain_per_second": args.steps * config["batch_size"] / elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(config["device"]) / 2**30
        if cuda
        else None,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(config["device"]) / 2**30
        if cuda
        else None,
        "last_losses": current_losses(model),
        "includes_data_loading": True,
        "workers": config["workers"],
        "includes_previews_and_epoch_validation": False,
    }
    write_json(run / "result.json", result)
    print(json.dumps(result, indent=2))
