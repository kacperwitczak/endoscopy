"""Wspólna inferencja pojedynczego obrazu dla wszystkich modeli."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import ExperimentConfig, config_from_dict
from .data.conditions import build_condition
from .data.transforms import ResizeSquare, image_to_tensor
from .models import DDPMScheduler, build_model
from .training.checkpointing import load_checkpoint
from .training.utils import resolve_device


def load_experiment_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[ExperimentConfig, dict]:
    """Wczytuje konfigurację zapisaną w checkpointcie."""

    checkpoint = load_checkpoint(checkpoint_path, device)
    saved = checkpoint.get("config")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint nie zawiera konfiguracji eksperymentu.")
    return config_from_dict(saved), checkpoint


@torch.no_grad()
def sample_diffusion(
    denoiser: torch.nn.Module,
    scheduler: DDPMScheduler,
    image: torch.Tensor,
    control: torch.Tensor | None,
    steps: int,
    strength: float,
) -> torch.Tensor:
    """Wykonuje SDEdit-style sampling DDIM dla pojedynczego lub wielu obrazów."""

    denoiser.eval()
    start = max(1, int((scheduler.timesteps - 1) * max(0.0, min(1.0, strength))))
    timestep = torch.full((image.shape[0],), start, device=image.device, dtype=torch.long)
    sample = scheduler.add_noise(image, torch.randn_like(image), timestep)
    step_ids = torch.linspace(start, 0, min(steps, start + 1), device=image.device).long()
    for index, step in enumerate(step_ids):
        previous = step_ids[index + 1] if index + 1 < len(step_ids) else torch.tensor(-1, device=image.device)
        current_t = torch.full_like(timestep, int(step.item()))
        previous_t = torch.full_like(timestep, int(previous.item()))
        prediction = denoiser(sample, current_t, control) if control is not None else denoiser(sample, current_t)
        sample = scheduler.ddim_step(prediction, current_t, previous_t, sample)
    return sample.clamp(-1, 1)


def translate_image(checkpoint_path: Path, input_path: Path, output_path: Path) -> None:
    """Translatuje pojedynczy obraz według modelu z checkpointu."""

    device = resolve_device("auto")
    config, checkpoint = load_experiment_from_checkpoint(checkpoint_path, device)
    with Image.open(input_path) as image:
        tensor = image_to_tensor(image.convert("RGB"))
    image_size = config.data.target.image_size if config.model.name.startswith("diffusion") else config.data.source.image_size
    tensor = ResizeSquare(image_size)(tensor).unsqueeze(0).to(device)
    if config.model.name in {"gan", "cut", "fastcut"}:
        built = build_model(config)
        if not isinstance(built, tuple):
            raise ValueError("Checkpoint GAN nie zawiera pary modeli.")
        generator, _ = built
        generator.load_state_dict(checkpoint["generator"])
        generator.to(device).eval()
        result = generator(build_condition(tensor))
    elif config.model.name in {"diffusion_target", "diffusion_restoration"}:
        denoiser = build_model(config)
        if isinstance(denoiser, tuple):
            raise ValueError("Checkpoint dyfuzji powinien zawierać jeden denoiser.")
        denoiser.load_state_dict(checkpoint["denoiser"])
        denoiser.to(device)
        params = config.model.params
        scheduler = DDPMScheduler(
            timesteps=int(params.get("timesteps", 1000)),
            beta_start=float(params.get("beta_start", 1e-4)),
            beta_end=float(params.get("beta_end", 0.02)),
        ).to(device)
        control = build_condition(tensor)
        if config.model.name == "diffusion_restoration":
            expected = int(params.get("control_channels", control.shape[1]))
            control = control if expected == control.shape[1] else control[:, 3:]
        else:
            control = None
        result = sample_diffusion(denoiser, scheduler, tensor, control, config.evaluation.sample_steps, config.evaluation.img2img_strength)
    else:
        raise ValueError(f"Nieznany model checkpointu: {config.model.name}")
    array = ((result[0].detach().cpu().clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 0).numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array)).save(output_path)
