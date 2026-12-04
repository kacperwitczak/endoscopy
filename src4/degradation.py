"""Apply the June degradation operators with per-frame probabilities."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from src.endo_diffusion_translate.config import SyntheticDegradationConfig
from src.endo_diffusion_translate.degradation import (
    _blur,
    _capsule_color_cast,
    _capsule_field_of_view,
    _downsample_quality,
    _radial_distort,
    _sample_strength,
    _sensor_noise,
    synthetic_capsule_degradation,
)


@dataclass
class ControlDegradationConfig(SyntheticDegradationConfig):
    always_downsample: bool = False
    probabilities: dict[str, float] = field(default_factory=dict)


def downsample_twice(image):
    height, width = image.shape[-2:]
    low = F.interpolate(image, size=(max(8, height // 2), max(8, width // 2)),
                        mode="bilinear", align_corners=False)
    return F.interpolate(low, size=(height, width), mode="bilinear", align_corners=False)


def _actual_downsample(image, strength):
    reduced = _downsample_quality(image, strength)
    return downsample_twice(image) if reduced is image else reduced


def degrade_control_batch(image, config):
    if not config.always_downsample and all(value == 1 for value in config.probabilities.values()):
        return synthetic_capsule_degradation(image, config)

    downsample = _actual_downsample if config.always_downsample else _downsample_quality
    operations = (
        ("fisheye", _radial_distort),
        ("downsample", downsample),
        ("blur", _blur),
        ("color_cast", _capsule_color_cast),
        ("noise", _sensor_noise),
        ("capsule_fov", _capsule_field_of_view),
    )
    strength = _sample_strength(len(image), config.min_strength, config.max_strength, image.device)
    unit = (image.clamp(-1, 1) + 1.0) * 0.5
    for name, transform in operations:
        probability = config.probabilities.get(name, 1.0)
        if probability == 0:
            continue
        degraded = transform(unit, strength)
        if probability < 1:
            active = torch.rand((len(unit), 1, 1, 1), device=unit.device) < probability
            degraded = torch.where(active, degraded, unit)
        unit = degraded
    return unit.clamp(0, 1) * 2.0 - 1.0
