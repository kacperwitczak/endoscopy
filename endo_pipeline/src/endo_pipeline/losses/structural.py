"""Straty zachowania struktury, koloru i gładkości."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..data.conditions import soft_edge_map, to_unit


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Liczy L1 opcjonalnie ograniczone maską pola widzenia."""

    if mask is None:
        return F.l1_loss(a, b)
    mask = _prepare_mask(mask, a)
    expanded_mask = mask.expand_as(a)
    return ((a - b).abs() * expanded_mask).sum() / expanded_mask.sum().clamp_min(1.0)


def masked_mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Liczy MSE, pomijając piksele oznaczone zerem w masce wiarygodności."""

    if mask is None:
        return F.mse_loss(a, b)
    expanded_mask = _prepare_mask(mask, a).expand_as(a)
    return ((a - b).square() * expanded_mask).sum() / expanded_mask.sum().clamp_min(1.0)


def _prepare_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Dopasowuje maskę ``[B,1,H,W]`` do rozmiaru tensora straty."""

    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.shape[-2:] != reference.shape[-2:]:
        mask = F.interpolate(mask.float(), size=reference.shape[-2:], mode="bilinear", align_corners=False)
    return mask.to(device=reference.device, dtype=reference.dtype).clamp(0, 1)


class EdgeConsistencyLoss(nn.Module):
    """Wymusza zachowanie krawędzi source w wygenerowanym obrazie."""

    def __init__(self, mode: str = "blurred_sobel") -> None:
        super().__init__()
        if mode not in {"sobel", "blurred_sobel"}:
            raise ValueError("Obsługiwane edge mode: sobel, blurred_sobel")
        self.mode = mode

    def forward(self, source: torch.Tensor, translated: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Porównuje mapy krawędzi dwóch batchy obrazów."""

        source_edge = soft_edge_map(source)
        translated_edge = soft_edge_map(translated)
        if self.mode == "blurred_sobel":
            source_edge = F.avg_pool2d(source_edge, 5, 1, 2)
            translated_edge = F.avg_pool2d(translated_edge, 5, 1, 2)
        if mask is not None:
            mask = _erode_valid_region(mask, source_edge.shape[-2:], radius=3)
        return masked_l1(source_edge, translated_edge, mask)


class LowFrequencyColorLoss(nn.Module):
    """Zachowuje układ chromatyczny source przy zmianie stylu."""

    def forward(self, source: torch.Tensor, translated: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Porównuje niskoczęstotliwościowe składowe chromatyczne."""

        src_unit = to_unit(source)[:, 1:3]
        fake_unit = to_unit(translated)[:, 1:3]
        if mask is None:
            src = F.adaptive_avg_pool2d(src_unit, 16)
            fake = F.adaptive_avg_pool2d(fake_unit, 16)
            pooled_mask = None
        else:
            mask = _prepare_mask(mask, source)
            pooled_mask = F.adaptive_avg_pool2d(mask, 16)
            denominator = pooled_mask.clamp_min(1e-6)
            src = F.adaptive_avg_pool2d(src_unit * mask, 16) / denominator
            fake = F.adaptive_avg_pool2d(fake_unit * mask, 16) / denominator
        return masked_l1(src, fake, pooled_mask)


class ReconstructionLoss(nn.Module):
    """L1 loss dla syntetycznych par degraded/clean."""

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Porównuje odtworzony obraz z czystym targetem."""

        return masked_l1(prediction, target, mask)


class TargetColorStatsLoss(nn.Module):
    """Dopasowuje średnią i odchylenie koloru fake do batcha targetu."""

    def forward(
        self,
        translated: torch.Tensor,
        target: torch.Tensor,
        translated_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Porównuje pierwsze i drugie momenty kanałów RGB."""

        fake = to_unit(translated)
        real = to_unit(target)
        fake_mean, fake_std = _masked_channel_stats(fake, translated_mask)
        real_mean, real_std = _masked_channel_stats(real, target_mask)
        return F.l1_loss(fake_mean, real_mean) + F.l1_loss(fake_std, real_std)


class TotalVariationLoss(nn.Module):
    """Ogranicza szum wysokoczęstotliwościowy wygenerowanego obrazu."""

    def forward(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Oblicza sumę średnich różnic poziomych i pionowych."""

        dx = image[:, :, :, 1:] - image[:, :, :, :-1]
        dy = image[:, :, 1:, :] - image[:, :, :-1, :]
        if mask is None:
            return dx.abs().mean() + dy.abs().mean()
        mask = _prepare_mask(mask, image)
        horizontal_mask = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        vertical_mask = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        dx = masked_l1(dx, torch.zeros_like(dx), horizontal_mask)
        dy = masked_l1(dy, torch.zeros_like(dy), vertical_mask)
        return dx + dy


def _masked_channel_stats(image: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Wylicza średnią i odchylenie kanałów z pominięciem nieważnego obszaru."""

    dims = (0, 2, 3)
    if mask is None:
        return image.mean(dims), image.std(dims)
    weights = _prepare_mask(mask, image)
    weight_sum = weights.sum(dims).clamp_min(1.0)
    mean = (image * weights).sum(dims) / weight_sum
    squared_weight_sum = weights.square().sum(dims)
    unbiased_denominator = (weight_sum - squared_weight_sum / weight_sum).clamp_min(1.0)
    variance = ((image - mean[None, :, None, None]).square() * weights).sum(dims) / unbiased_denominator
    return mean, variance.clamp_min(1e-8).sqrt()


def _erode_valid_region(mask: torch.Tensor, size: tuple[int, int], radius: int) -> torch.Tensor:
    """Pomija kilka pikseli przy brzegu maski, gdzie filtr krawędzi miesza regiony."""

    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    mask = F.interpolate(mask.float(), size=size, mode="nearest")
    invalid = (mask < 0.999).float()
    kernel = radius * 2 + 1
    invalid = F.max_pool2d(invalid, kernel_size=kernel, stride=1, padding=radius)
    return (1.0 - invalid).clamp(0, 1)
