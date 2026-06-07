from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from endo_translate.data import _resize_square, _to_normalized_tensor, build_condition
from endo_translate.utils import denormalize, ensure_dir

from .config import DataConfig, ExperimentConfig
from .models import ControlledDenoiserUNet, DDPMScheduler
from .train_control import control_channels, control_from_condition, translate_controlled


def translate_image(
    image_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    image_size: int = 256,
    sample_steps: int | None = None,
    img2img_strength: float | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ExperimentConfig()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved = checkpoint.get("config", {})
    if isinstance(saved.get("diffusion"), dict):
        for key, value in saved["diffusion"].items():
            if hasattr(cfg.diffusion, key):
                setattr(cfg.diffusion, key, value)
    if isinstance(saved.get("data"), dict):
        for key, value in saved["data"].items():
            if hasattr(cfg.data, key):
                setattr(cfg.data, key, value)
    if isinstance(saved.get("synthetic_degradation"), dict):
        for key, value in saved["synthetic_degradation"].items():
            if hasattr(cfg.synthetic_degradation, key):
                setattr(cfg.synthetic_degradation, key, value)
    cfg.data.image_size = image_size
    denoiser = ControlledDenoiserUNet(
        control_channels=control_channels(cfg),
        base_channels=cfg.diffusion.base_channels,
        res_blocks=cfg.diffusion.res_blocks,
    ).to(device)
    scheduler = DDPMScheduler(
        timesteps=cfg.diffusion.timesteps,
        beta_start=cfg.diffusion.beta_start,
        beta_end=cfg.diffusion.beta_end,
    ).to(device)
    denoiser.load_state_dict(checkpoint["denoiser"])
    denoiser.eval()

    image = Image.open(image_path).convert("RGB")
    image = _resize_square(image, cfg.data.image_size)
    source = _to_normalized_tensor(image).unsqueeze(0).to(device)
    full_condition = build_condition(source[0].cpu(), cfg.data).unsqueeze(0).to(device)
    control = control_from_condition(full_condition, cfg)
    fake = translate_controlled(
        denoiser,
        scheduler,
        source,
        control,
        sample_steps or cfg.diffusion.sample_steps,
        cfg.diffusion.img2img_strength if img2img_strength is None else img2img_strength,
    )[0].cpu()
    out = denormalize(fake).permute(1, 2, 0).numpy()
    ensure_dir(output_path.parent)
    Image.fromarray((out * 255).round().astype("uint8")).save(output_path)


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    parser = argparse.ArgumentParser(description="Translate one capsule image with structure-only ControlNet diffusion.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=data_defaults.image_size)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--img2img-strength", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    translate_image(args.image, args.checkpoint, args.output, args.image_size, args.sample_steps, args.img2img_strength)


if __name__ == "__main__":
    main()
