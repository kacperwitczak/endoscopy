"""Syntetyczna degradacja możliwa do zastosowania w każdej domenie.

Transformacja działa na tensorach w zakresie ``[-1, 1]`` i może być używana
zarówno dla obrazów Capsule, jak i Hyper-Kvasir. Nie zakłada nazwy datasetu.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import DegradationConfig


class SyntheticCapsuleDegradation:
    """Tworzy capsule-like wariant obrazu za pomocą losowych degradacji.

    Klasa jest bezstanowa z punktu widzenia modelu. Losowość jest pobierana z
    generatora PyTorch, dzięki czemu transformacja może działać na CPU lub GPU.
    """

    def __init__(self, config: DegradationConfig) -> None:
        """Tworzy transformację na podstawie konfiguracji domeny."""

        self.config = config

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Zwraca zdegradowany obraz o tym samym kształcie i zakresie."""

        return self._apply(image, None)[0]

    def apply_with_mask(self, image: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Degraduje obraz i wspólnie przenosi maskę przez zmianę geometrii."""

        return self._apply(image, valid_mask)

    def _apply(self, image: torch.Tensor, valid_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Wspólna implementacja, dzięki której decyzje losowe są współdzielone."""

        if not self.config.enabled:
            return image, valid_mask
        pipeline_probability = self._clip_probability(self.config.probability)
        if pipeline_probability <= 0.0:
            return image, valid_mask
        batched = image.ndim == 4
        batch = image if batched else image.unsqueeze(0)
        if valid_mask is not None:
            mask_batch = valid_mask if valid_mask.ndim == 4 else valid_mask.unsqueeze(0)
            if (
                mask_batch.shape[0] != batch.shape[0]
                or mask_batch.shape[1] != 1
                or mask_batch.shape[-2:] != batch.shape[-2:]
            ):
                raise ValueError("Maska degradacji musi mieć kształt [1,H,W] albo [B,1,H,W].")
            mask_batch = mask_batch.to(device=batch.device, dtype=torch.float32)
            original_mask_batch = mask_batch.clone()
        else:
            mask_batch = None
            original_mask_batch = None
        low = max(0.0, min(1.0, self.config.min_strength))
        high = max(low, min(1.0, self.config.max_strength))
        strength = torch.empty(batch.shape[0], 1, 1, 1, device=batch.device).uniform_(low, high)
        unit = (batch.clamp(-1, 1) + 1.0) * 0.5
        pipeline_mask = self._probability_mask(batch.shape[0], pipeline_probability, batch.device)
        if self.config.fisheye:
            candidate = self._radial_distort(unit, strength)
            candidate_mask = self._radial_distort(mask_batch, strength).clamp(0, 1) if mask_batch is not None else None
            selected = self._select_operation(unit, candidate, "fisheye", mask_batch, candidate_mask)
            if mask_batch is None:
                unit = selected
            else:
                unit, mask_batch = selected
        if self.config.downsample:
            candidate = self._downsample(unit, strength)
            selected = self._select_operation(unit, candidate, "downsample", mask_batch, mask_batch)
            if mask_batch is None:
                unit = selected
            else:
                unit, mask_batch = selected
        if self.config.blur:
            candidate = self._blur(unit, strength)
            selected = self._select_operation(unit, candidate, "blur", mask_batch, mask_batch)
            if mask_batch is None:
                unit = selected
            else:
                unit, mask_batch = selected
        if self.config.color_cast:
            candidate = self._color_cast(unit, strength)
            selected = self._select_operation(unit, candidate, "color_cast", mask_batch, mask_batch)
            if mask_batch is None:
                unit = selected
            else:
                unit, mask_batch = selected
        if self.config.noise:
            candidate = self._noise(unit, strength)
            selected = self._select_operation(unit, candidate, "noise", mask_batch, mask_batch)
            if mask_batch is None:
                unit = selected
            else:
                unit, mask_batch = selected
        if self.config.capsule_fov:
            candidate = self._field_of_view(unit, strength)
            if mask_batch is not None:
                candidate_mask = mask_batch * self._field_of_view_mask(mask_batch, strength)
            else:
                candidate_mask = None
            selected = self._select_operation(unit, candidate, "capsule_fov", mask_batch, candidate_mask)
            if mask_batch is None:
                unit = selected
            else:
                unit, mask_batch = selected
        result = unit.clamp(0, 1) * 2.0 - 1.0
        result = torch.where(pipeline_mask, result, batch)
        if mask_batch is not None:
            mask_batch = torch.where(pipeline_mask, mask_batch, original_mask_batch).clamp(0, 1)
            mask_result = mask_batch if batched else mask_batch.squeeze(0)
        else:
            mask_result = None
        image_result = result if batched else result.squeeze(0)
        return image_result, mask_result

    @staticmethod
    def _clip_probability(probability: float) -> float:
        """Ogranicza prawdopodobieństwo do przedziału [0, 1]."""

        return max(0.0, min(1.0, float(probability)))

    @staticmethod
    def _probability_mask(batch_size: int, probability: float, device: torch.device) -> torch.Tensor:
        """Losuje niezależną decyzję dla każdego obrazu w batchu."""

        if probability >= 1.0:
            return torch.ones(batch_size, 1, 1, 1, device=device, dtype=torch.bool)
        if probability <= 0.0:
            return torch.zeros(batch_size, 1, 1, 1, device=device, dtype=torch.bool)
        return torch.rand(batch_size, 1, 1, 1, device=device) < probability

    def _select_operation(
        self,
        original: torch.Tensor,
        candidate: torch.Tensor,
        operation: str,
        valid_mask: torch.Tensor | None = None,
        candidate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Wybiera niezależnie, dla których obrazów zastosować operację."""

        # Brak wpisu oznacza neutralny fallback dla konfiguracji tworzonej
        # bezpośrednio w Pythonie. Eksperymenty YAML dziedziczą pełną mapę z
        # configs/degradation_defaults.yaml.
        probability = self._clip_probability(self.config.probabilities.get(operation, 0.5))
        mask = self._probability_mask(original.shape[0], probability, original.device)
        image_result = torch.where(mask, candidate, original)
        if valid_mask is None:
            return image_result
        if candidate_mask is None:
            candidate_mask = valid_mask
        return image_result, torch.where(mask, candidate_mask, valid_mask)

    @staticmethod
    def _grid(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.linspace(-1.0, 1.0, height, device=device)
        x = torch.linspace(-1.0, 1.0, width, device=device)
        return torch.meshgrid(y, x, indexing="ij")

    def _radial_distort(self, image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        _, _, height, width = image.shape
        y, x = self._grid(height, width, image.device)
        radius2 = x.square() + y.square()
        coeff = -0.22 * strength.view(-1, 1, 1)
        scale = 1.0 + coeff * radius2.unsqueeze(0)
        grid = torch.stack((x.unsqueeze(0) * scale, y.unsqueeze(0) * scale), dim=-1)
        return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def _downsample(self, image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        _, _, height, width = image.shape
        factor = int(torch.empty((), device=image.device).uniform_(1.0, 1.0 + 3.0 * float(strength.mean())).round().item())
        if factor <= 1:
            return image
        low = F.interpolate(image, size=(max(8, height // factor), max(8, width // factor)), mode="bilinear", align_corners=False)
        return F.interpolate(low, size=(height, width), mode="bilinear", align_corners=False)

    @staticmethod
    def _blur(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        alpha = (0.15 + 0.55 * strength).clamp(0, 1)
        blurred = F.avg_pool2d(image, kernel_size=5, stride=1, padding=2)
        return image * (1.0 - alpha) + blurred * alpha

    @staticmethod
    def _color_cast(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        gains = torch.cat([1.05 + 0.25 * strength, 0.98 + 0.20 * strength, 0.80 - 0.18 * strength], dim=1)
        shifted = image * gains
        gray = shifted.mean(dim=1, keepdim=True)
        saturation = 0.85 - 0.25 * strength
        shifted = gray * (1.0 - saturation) + shifted * saturation
        contrast = 0.92 - 0.18 * strength
        return (shifted - 0.5) * contrast + 0.5

    @staticmethod
    def _noise(image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        return image + torch.randn_like(image) * (0.015 + 0.055 * strength)

    def _field_of_view(self, image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = image.shape
        y, x = self._grid(height, width, image.device)
        mask = self._field_of_view_mask(image, strength)
        vignette = (1.0 - 0.45 * (x.square() + y.square()).clamp(0, 1)).view(1, 1, height, width)
        return (image * mask * vignette).expand(batch, -1, -1, -1)

    def _field_of_view_mask(self, image: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = image.shape
        y, x = self._grid(height, width, image.device)
        radius = 0.98 - 0.06 * float(strength.mean())
        circle = (x.square() + y.square()) < radius * radius
        octagon = (x.abs() + y.abs()) < 1.34
        mask = (circle & octagon).float().view(1, 1, height, width)
        return F.avg_pool2d(mask, kernel_size=5, stride=1, padding=2).clamp(0, 1).expand(batch, -1, -1, -1)
