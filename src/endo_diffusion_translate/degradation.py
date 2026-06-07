from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import SyntheticDegradationConfig


def synthetic_capsule_degradation(image: torch.Tensor, cfg: SyntheticDegradationConfig) -> torch.Tensor:
    """Make clean target-domain images look more like capsule frames.

    Input and output tensors are expected in the repository's normalized image
    range: [-1, 1]. The transform is intentionally stochastic and non-learned;
    it creates paired data for restoration-style ControlNet training.
    """
    if not cfg.enabled:
        return image

    batch_size = image.shape[0]
    device = image.device
    strength = _sample_strength(batch_size, cfg.min_strength, cfg.max_strength, device)
    unit = (image.clamp(-1, 1) + 1.0) * 0.5

    if cfg.fisheye:
        unit = _radial_distort(unit, strength)
    if cfg.downsample:
        unit = _downsample_quality(unit, strength)
    if cfg.blur:
        unit = _blur(unit, strength)
    if cfg.color_cast:
        unit = _capsule_color_cast(unit, strength)
    if cfg.noise:
        unit = _sensor_noise(unit, strength)
    if cfg.capsule_fov:
        unit = _capsule_field_of_view(unit, strength)

    return unit.clamp(0, 1) * 2.0 - 1.0


def _sample_strength(batch_size: int, min_strength: float, max_strength: float, device: torch.device) -> torch.Tensor:
    lo = max(0.0, min(1.0, min_strength))
    hi = max(lo, min(1.0, max_strength))
    return torch.empty(batch_size, 1, 1, 1, device=device).uniform_(lo, hi)


def _radial_distort(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    batch_size, _, height, width = image.shape
    y, x = _normalized_grid(height, width, image.device)
    radius2 = x.square() + y.square()
    # Negative coefficient gives a mild barrel/fisheye look.
    coeff = -0.22 * strength.view(batch_size, 1, 1)
    scale = 1.0 + coeff * radius2.unsqueeze(0)
    grid = torch.stack((x.unsqueeze(0) * scale, y.unsqueeze(0) * scale), dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _downsample_quality(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    _, _, height, width = image.shape
    mean_strength = float(strength.detach().mean().cpu().item())
    factor = int(torch.empty((), device=image.device).uniform_(1.0, 1.0 + 3.0 * mean_strength).round().item())
    if factor <= 1:
        return image
    low = F.interpolate(image, size=(max(8, height // factor), max(8, width // factor)), mode="bilinear", align_corners=False)
    return F.interpolate(low, size=(height, width), mode="bilinear", align_corners=False)


def _blur(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    alpha = (0.15 + 0.55 * strength).clamp(0, 1)
    blurred = F.avg_pool2d(image, kernel_size=5, stride=1, padding=2)
    return image * (1.0 - alpha) + blurred * alpha


def _capsule_color_cast(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    gains = torch.cat(
        [
            1.05 + 0.25 * strength,
            0.98 + 0.20 * strength,
            0.80 - 0.18 * strength,
        ],
        dim=1,
    )
    shifted = image * gains
    gray = shifted.mean(dim=1, keepdim=True)
    saturation = 0.85 - 0.25 * strength
    shifted = gray * (1.0 - saturation) + shifted * saturation
    contrast = 0.92 - 0.18 * strength
    shifted = (shifted - 0.5) * contrast + 0.5
    return shifted


def _sensor_noise(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    noise_std = 0.015 + 0.055 * strength
    return image + torch.randn_like(image) * noise_std


def _capsule_field_of_view(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    batch_size, _, height, width = image.shape
    y, x = _normalized_grid(height, width, image.device)
    ax = x.abs()
    ay = y.abs()
    mean_strength = float(strength.detach().mean().cpu().item())
    radius = 0.98 - 0.06 * mean_strength
    circle = (x.square() + y.square()) < (radius * radius)
    octagon = (ax + ay) < 1.34
    mask = (circle & octagon).float().view(1, 1, height, width)
    mask = F.avg_pool2d(mask, kernel_size=5, stride=1, padding=2).clamp(0, 1)
    vignette = (1.0 - 0.45 * (x.square() + y.square()).clamp(0, 1)).view(1, 1, height, width)
    masked = image * mask * vignette
    return masked.expand(batch_size, -1, -1, -1)


def _normalized_grid(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.linspace(-1.0, 1.0, height, device=device)
    x = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return yy, xx
