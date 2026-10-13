"""Deterministic differentiable tensor interpolation used by both generators."""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def resize_matrix(source, target, device, dtype):
    """Fixed align_corners=False bilinear weights; no CUDA atomic backward."""
    position = (torch.arange(target, dtype=torch.float64) + 0.5) * (
        source / target
    ) - 0.5
    lower = position.floor().long()
    fraction = position - lower
    coordinate = torch.arange(source)[None, :]
    weights = (coordinate == lower.clamp(0, source - 1)[:, None]) * (
        1 - fraction[:, None]
    ) + (coordinate == (lower + 1).clamp(0, source - 1)[:, None]) * fraction[:, None]
    return weights.to(device=device, dtype=dtype)


def resize_bilinear(image, size):
    """Differentiable deterministic separable interpolation using fixed GEMMs.

    Same sampling geometry as bilinear align_corners=False, without antialias.
    For this experiment the encoder upsamples 256→336, so antialias is unnecessary.
    """
    height, width = size
    if image.shape[-2:] == (height, width):
        return image
    wh = resize_matrix(image.shape[-2], height, image.device, image.dtype)
    ww = resize_matrix(image.shape[-1], width, image.device, image.dtype)
    return torch.matmul(wh, torch.matmul(image, ww.T))
