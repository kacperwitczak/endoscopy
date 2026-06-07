from __future__ import annotations

import argparse
import random
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from .config import DataConfig, ExperimentConfig, condition_channels
from .data import EndoscopyImageFolder, build_dataloader
from .losses import EdgeConsistencyLoss
from .models import ResUNetGenerator
from .train import mask_from_condition
from .utils import AverageMeter, denormalize, ensure_dir, save_json, save_translation_grid, seed_everything


def _update_dataclass_from_dict(instance: object, values: dict[str, Any]) -> None:
    known_fields = {field.name for field in fields(instance)}
    for key, value in values.items():
        if key in known_fields:
            setattr(instance, key, value)


def apply_checkpoint_config(cfg: ExperimentConfig, checkpoint: dict[str, Any]) -> None:
    saved = checkpoint.get("config")
    if not isinstance(saved, dict):
        return
    if isinstance(saved.get("data"), dict):
        _update_dataclass_from_dict(cfg.data, saved["data"])
    if isinstance(saved.get("model"), dict):
        _update_dataclass_from_dict(cfg.model, saved["model"])
    if isinstance(saved.get("losses"), dict):
        _update_dataclass_from_dict(cfg.losses, saved["losses"])


def load_generator(checkpoint_path: Path, cfg: ExperimentConfig, device: torch.device) -> ResUNetGenerator:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    apply_checkpoint_config(cfg, checkpoint)
    cfg.model.generator_in_channels = condition_channels(cfg.data)
    generator = ResUNetGenerator(
        in_channels=cfg.model.generator_in_channels,
        out_channels=cfg.model.generator_out_channels,
        base_channels=cfg.model.generator_base_channels,
        res_blocks=cfg.model.generator_res_blocks,
    ).to(device)
    generator_state = checkpoint.get("generator")
    if generator_state is None:
        generator_state = checkpoint["generators"]["ab"]
    generator.load_state_dict(generator_state)
    generator.eval()
    return generator


def evaluate(cfg: ExperimentConfig, checkpoint_path: Path, output_dir: Path, max_batches: int = 25) -> None:
    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ensure_dir(output_dir)
    generator = load_generator(checkpoint_path, cfg, device)
    loader = build_dataloader(cfg.data, training=False)
    edge_loss = EdgeConsistencyLoss(cfg.losses.edge_mode).to(device)
    meter = AverageMeter()

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="evaluating")):
            source = batch["source"].to(device, non_blocking=True)
            source_condition = batch["source_condition"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            fake = generator(source_condition)
            mask = mask_from_condition(source_condition, cfg.data)
            edge = edge_loss(source, fake, mask)
            l1 = torch.nn.functional.l1_loss(source, fake)
            meter.update(edge_consistency=float(edge.cpu()), input_l1=float(l1.cpu()))
            save_translation_grid(
                source,
                source_condition,
                fake,
                target,
                output_dir / "grids" / f"batch_{batch_idx:04d}.png",
            )
            if batch_idx + 1 >= max_batches:
                break

    save_json(meter.mean(), output_dir / "metrics.json")


def evaluate_by_class(
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    output_dir: Path,
    samples_per_class: int = 8,
    classes: list[str] | None = None,
    seed: int = 42,
) -> None:
    seed_everything(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ensure_dir(output_dir)
    class_dir = ensure_dir(output_dir / "by_class")
    generator = load_generator(checkpoint_path, cfg, device)

    dataset = EndoscopyImageFolder(
        cfg.data.capsule_root,
        cfg.data,
        classes=tuple(classes or ()),
        max_images=None,
        training=False,
    )

    paths_by_class: dict[str, list[Path]] = {}
    for path in dataset.paths:
        paths_by_class.setdefault(path.parent.name, []).append(path)
    path_to_index = {path: index for index, path in enumerate(dataset.paths)}

    rows = []
    rng = random.Random(seed)
    for class_name, paths in sorted(paths_by_class.items()):
        selected = rng.sample(paths, k=min(samples_per_class, len(paths)))
        source_batch = []
        condition_batch = []
        for path in selected:
            sample = dataset[path_to_index[path]]
            source_batch.append(sample.image)
            condition_batch.append(sample.condition)
        if not source_batch:
            continue

        source = torch.stack(source_batch, dim=0).to(device)
        condition = torch.stack(condition_batch, dim=0).to(device)
        with torch.no_grad():
            fake = generator(condition)

        condition_vis = condition[:, 3:4].repeat(1, 3, 1, 1).clamp(0, 1)
        grid = make_grid(
            torch.cat([denormalize(source), condition_vis, denormalize(fake)], dim=0),
            nrow=len(selected),
            padding=2,
        )
        safe_name = "".join(ch.lower() if ch.isalnum() else "_" for ch in class_name).strip("_")
        out_path = class_dir / f"{safe_name}.png"
        save_image(grid, out_path)
        rows.append({"class": class_name, "count": len(selected), "grid": str(out_path)})

    save_json({"classes": rows}, output_dir / "by_class_metrics.json")


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    parser = argparse.ArgumentParser(description="Evaluate a trained endoscopy translator.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval"))
    parser.add_argument("--capsule-root", type=Path, default=data_defaults.capsule_root)
    parser.add_argument("--classical-root", type=Path, default=data_defaults.classical_root)
    parser.add_argument("--image-size", type=int, default=data_defaults.image_size)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=25)
    parser.add_argument("--by-class", action="store_true", help="Save separate evaluation grids for source classes.")
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--classes", nargs="*", default=None, help="Optional source class names to evaluate.")
    parser.add_argument("--eval-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig()
    cfg.data.capsule_root = args.capsule_root
    cfg.data.classical_root = args.classical_root
    cfg.data.image_size = args.image_size
    cfg.data.batch_size = args.batch_size
    evaluate(cfg, args.checkpoint, args.output_dir, args.max_batches)
    if args.by_class:
        evaluate_by_class(cfg, args.checkpoint, args.output_dir, args.samples_per_class, args.classes, args.eval_seed)


if __name__ == "__main__":
    main()
