"""Shared RGB reconstruction protocol: identical clipping, PSNR and LPIPS."""

import math

import torch

from src.metrics.content_metrics import content_metrics


def reconstruction_metrics(source, raw_rgb, lpips_model=None, *, sobel=None):
    """One clipping policy for every reported metric and visualization."""
    if raw_rgb.shape != source.shape or raw_rgb.ndim != 4 or raw_rgb.shape[1] != 3:
        raise ValueError("Expected matching RGB BCHW reconstruction tensors")
    if not torch.isfinite(raw_rgb).all():
        raise FloatingPointError("RAE returned NaN/Inf")
    clipped = raw_rgb.float().clamp(0, 1)
    reconstructed = clipped * 2 - 1
    metrics = content_metrics(
        source, reconstructed, lpips_model=lpips_model, sobel=sobel
    )
    mse = float(((source.float() + 1) / 2 - clipped).square().mean())
    metrics["psnr_db"] = -10 * math.log10(max(mse, 1e-12))
    metrics.update(
        raw_rgb_min=float(raw_rgb.min()),
        raw_rgb_max=float(raw_rgb.max()),
        clipped_fraction=float(((raw_rgb < 0) | (raw_rgb > 1)).float().mean()),
    )
    return reconstructed, metrics
