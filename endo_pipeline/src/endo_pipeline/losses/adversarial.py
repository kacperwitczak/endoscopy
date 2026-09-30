"""Straty adversarialne dla PatchGAN."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GANLoss(nn.Module):
    """LSGAN lub BCE loss z automatycznie dopasowanym targetem."""

    def __init__(self, mode: str = "lsgan") -> None:
        """Tworzy loss w trybie ``lsgan`` albo ``bce``."""

        super().__init__()
        if mode not in {"lsgan", "bce"}:
            raise ValueError("mode musi być 'lsgan' albo 'bce'")
        self.mode = mode

    def forward(self, prediction: torch.Tensor, target_is_real: bool, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Oblicza stratę PatchGAN, opcjonalnie pomijając nieważne pola obrazu."""

        target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        if self.mode == "lsgan":
            elementwise = F.mse_loss(prediction, target, reduction="none")
        else:
            elementwise = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
        if valid_mask is None:
            return elementwise.mean()
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        weights = F.interpolate(valid_mask.float(), size=prediction.shape[-2:], mode="area")
        # PatchGAN ma szerokie pole recepcyjne, więc pomijamy też kilka
        # sąsiednich patchy, które widziałyby krawędź wypełnionego prostokąta.
        invalid = (weights < 0.999).to(elementwise.dtype)
        invalid = F.max_pool2d(invalid, kernel_size=5, stride=1, padding=2)
        weights = (1.0 - invalid).to(elementwise.dtype)
        return (elementwise * weights).sum() / weights.expand_as(elementwise).sum().clamp_min(1.0)
