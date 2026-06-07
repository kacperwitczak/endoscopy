from __future__ import annotations

import argparse
import random
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
from torchvision.utils import make_grid, save_image

from endo_translate.data import EndoscopyImageFolder
from endo_translate.utils import denormalize, ensure_dir, save_json, seed_everything

from .config import DataConfig, ExperimentConfig, condition_channels
from .models import CUTGenerator


def _update_dataclass_from_dict(instance: object, values: dict[str, Any]) -> None:
    known = {field.name for field in fields(instance)}
    for key, value in values.items():
        if key in known:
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


def load_generator(checkpoint_path: Path, cfg: ExperimentConfig, device: torch.device) -> CUTGenerator:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    apply_checkpoint_config(cfg, checkpoint)
    cfg.model.generator_in_channels = condition_channels(cfg.data)
    generator = CUTGenerator(
        in_channels=cfg.model.generator_in_channels,
        out_channels=cfg.model.generator_out_channels,
        base_channels=cfg.model.generator_base_channels,
        res_blocks=cfg.model.generator_res_blocks,
    ).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    return generator


def evaluate_by_class(
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    output_dir: Path,
    samples_per_class: int = 8,
    classes: list[str] | None = None,
    seed: int = 42,
) -> None:
    seed_everything(seed)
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
    parser = argparse.ArgumentParser(description="Evaluate CUT/FastCUT translator by source class.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval_cut"))
    parser.add_argument("--capsule-root", type=Path, default=data_defaults.capsule_root)
    parser.add_argument("--image-size", type=int, default=data_defaults.image_size)
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--classes", nargs="*", default=None)
    parser.add_argument("--eval-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig()
    cfg.data.capsule_root = args.capsule_root
    cfg.data.image_size = args.image_size
    evaluate_by_class(cfg, args.checkpoint, args.output_dir, args.samples_per_class, args.classes, args.eval_seed)


if __name__ == "__main__":
    main()
