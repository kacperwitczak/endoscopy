from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .config import DataConfig, ExperimentConfig
from .data import _resize_square, _to_normalized_tensor, build_condition
from .evaluate import load_generator
from .utils import denormalize, ensure_dir


def translate_image(
    image_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    image_size: int = 256,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ExperimentConfig()
    cfg.data.image_size = image_size
    generator = load_generator(checkpoint_path, cfg, device)

    image = Image.open(image_path).convert("RGB")
    image = _resize_square(image, image_size)
    tensor = _to_normalized_tensor(image)
    condition = build_condition(tensor, cfg.data).unsqueeze(0).to(device)
    with torch.no_grad():
        fake = generator(condition)[0].cpu()
    out = denormalize(fake).permute(1, 2, 0).numpy()
    out_image = Image.fromarray((out * 255).round().astype("uint8"))
    ensure_dir(output_path.parent)
    out_image.save(output_path)


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    parser = argparse.ArgumentParser(description="Translate one capsule frame to classical-endoscopy style.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=data_defaults.image_size)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    translate_image(args.image, args.checkpoint, args.output, args.image_size)


if __name__ == "__main__":
    main()
