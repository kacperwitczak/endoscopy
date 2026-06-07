from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from endo_translate.data import _resize_square, _to_normalized_tensor, build_condition
from endo_translate.utils import denormalize, ensure_dir

from .config import DataConfig, ExperimentConfig, condition_channels
from .models import CUTGenerator


def translate_image(image_path: Path, checkpoint_path: Path, output_path: Path, image_size: int = 256) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ExperimentConfig()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved = checkpoint.get("config", {})
    if isinstance(saved.get("model"), dict):
        for key, value in saved["model"].items():
            if hasattr(cfg.model, key):
                setattr(cfg.model, key, value)
    cfg.data.image_size = image_size
    cfg.model.generator_in_channels = condition_channels(cfg.data)
    generator = CUTGenerator(
        in_channels=cfg.model.generator_in_channels,
        out_channels=cfg.model.generator_out_channels,
        base_channels=cfg.model.generator_base_channels,
        res_blocks=cfg.model.generator_res_blocks,
    ).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    image = Image.open(image_path).convert("RGB")
    image = _resize_square(image, cfg.data.image_size)
    tensor = _to_normalized_tensor(image)
    condition = build_condition(tensor, cfg.data).unsqueeze(0).to(device)
    with torch.no_grad():
        fake = generator(condition)[0].cpu()
    out = denormalize(fake).permute(1, 2, 0).numpy()
    ensure_dir(output_path.parent)
    Image.fromarray((out * 255).round().astype("uint8")).save(output_path)


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    parser = argparse.ArgumentParser(description="Translate one capsule image with CUT/FastCUT.")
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
