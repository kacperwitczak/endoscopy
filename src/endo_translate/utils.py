from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid, save_image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def list_images(
    root: Path,
    classes: Iterable[str] | None = None,
    exclude_classes: Iterable[str] | None = None,
) -> list[Path]:
    root = Path(root)
    class_filter = {c.lower() for c in classes or []}
    excluded = {c.lower() for c in exclude_classes or []}
    paths: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        class_name = path.parent.name.lower()
        if class_filter and class_name not in class_filter:
            continue
        if excluded and class_name in excluded:
            continue
        paths.append(path)
    return sorted(paths)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: dict, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def denormalize(image: torch.Tensor) -> torch.Tensor:
    return (image.clamp(-1, 1) + 1) * 0.5


def save_translation_grid(
    source: torch.Tensor,
    condition: torch.Tensor,
    fake: torch.Tensor,
    target: torch.Tensor | None,
    path: Path,
    max_items: int = 4,
) -> None:
    rows = [denormalize(source[:max_items])]
    if condition.shape[1] > 3:
        cond_vis = condition[:max_items, 3:4].repeat(1, 3, 1, 1)
        rows.append(cond_vis.clamp(0, 1))
    rows.append(denormalize(fake[:max_items]))
    if target is not None:
        rows.append(denormalize(target[:max_items]))
    grid = make_grid(torch.cat(rows, dim=0), nrow=max_items, padding=2)
    ensure_dir(path.parent)
    save_image(grid, path)


def pil_load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


class AverageMeter:
    def __init__(self) -> None:
        self.values: dict[str, list[float]] = {}

    def update(self, **kwargs: float) -> None:
        for key, value in kwargs.items():
            if math.isfinite(float(value)):
                self.values.setdefault(key, []).append(float(value))

    def mean(self) -> dict[str, float]:
        return {key: float(np.mean(values)) for key, values in self.values.items() if values}

    def reset(self) -> None:
        self.values.clear()
