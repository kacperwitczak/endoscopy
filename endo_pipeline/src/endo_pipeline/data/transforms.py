"""Proste, składane transformacje obrazów."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from ..config import DomainConfig
from .conditions import build_condition
from .degradation import SyntheticCapsuleDegradation


class Compose:
    """Wykonuje listę transformacji w zadanej kolejności."""

    def __init__(self, transforms: Iterable[Callable[[torch.Tensor], torch.Tensor]]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        for transform in self.transforms:
            image = transform(image)
        return image

    def apply_with_mask(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Transformuje obraz i maskę razem.

        Własna transformacja zmieniająca geometrię powinna udostępnić
        ``apply_with_mask``; transformacja wyłącznie fotometryczna może
        implementować tylko ``__call__``.
        """

        for transform in self.transforms:
            apply_pair = getattr(transform, "apply_with_mask", None)
            if apply_pair is None:
                # Degradacje fotometryczne zmieniają obraz, ale nie położenie maski.
                image = transform(image)
            else:
                image, mask = apply_pair(image, mask)
        return image, mask


class RandomHorizontalFlip:
    """Odwraca obraz poziomo z zadanym prawdopodobieństwem."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return torch.flip(image, dims=(-1,)) if random.random() < self.probability else image

    def apply_with_mask(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Odbija obraz i maskę jednym wspólnym losowaniem."""

        if random.random() < self.probability:
            return torch.flip(image, dims=(-1,)), torch.flip(mask, dims=(-1,))
        return image, mask


class ResizeSquare:
    """Skaluje tensor do kwadratowego rozmiaru eksperymentu."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return F.interpolate(image.unsqueeze(0), size=(self.size, self.size), mode="bilinear", align_corners=False).squeeze(0)

    def apply_with_mask(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Skaluje obraz interpolacją biliniową, a maskę metodą nearest."""

        resized_image = F.interpolate(image.unsqueeze(0), size=(self.size, self.size), mode="bilinear", align_corners=False).squeeze(0)
        resized_mask = F.interpolate(mask.unsqueeze(0).float(), size=(self.size, self.size), mode="nearest").squeeze(0)
        return resized_image, resized_mask.to(dtype=mask.dtype)


class RandomVerticalFlip:
    """Odwraca obraz pionowo z zadanym prawdopodobieństwem."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return torch.flip(image, dims=(-2,)) if random.random() < self.probability else image

    def apply_with_mask(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Odbija obraz i maskę jednym wspólnym losowaniem."""

        if random.random() < self.probability:
            return torch.flip(image, dims=(-2,)), torch.flip(mask, dims=(-2,))
        return image, mask


TRANSFORM_REGISTRY: dict[str, Callable[..., Callable[[torch.Tensor], torch.Tensor]]] = {
    "resize_square": ResizeSquare,
    "hflip": RandomHorizontalFlip,
    "vflip": RandomVerticalFlip,
}


def register_transform(name: str) -> Callable[[Callable[..., Callable[[torch.Tensor], torch.Tensor]]], Callable[..., Callable[[torch.Tensor], torch.Tensor]]]:
    """Rejestruje fabrykę transformacji możliwą do użycia w YAML."""

    def decorator(factory: Callable[..., Callable[[torch.Tensor], torch.Tensor]]):
        if name in TRANSFORM_REGISTRY:
            raise ValueError(f"Transformacja już zarejestrowana: {name}")
        TRANSFORM_REGISTRY[name] = factory
        return factory

    return decorator


def _build_transform(spec: str | dict[str, Any], default_size: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Buduje jedną transformację z nazwy lub mapy YAML."""

    if isinstance(spec, str):
        name, params = spec, {}
    else:
        name = str(spec.get("name"))
        params = {key: value for key, value in spec.items() if key != "name"}
    if name == "resize_square" and "size" not in params:
        params["size"] = default_size
    try:
        return TRANSFORM_REGISTRY[name](**params)
    except KeyError as exc:
        raise ValueError(f"Nieznana transformacja: {name}") from exc


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Konwertuje PIL RGB do tensora w zakresie ``[-1, 1]``."""

    from torchvision.transforms.functional import to_tensor

    return to_tensor(image) * 2.0 - 1.0


def build_image_transform(config: DomainConfig, training: bool) -> Compose:
    """Buduje pipeline transformacji dla pojedynczej domeny."""

    specs: list[str | dict[str, Any]] = list(config.transforms)
    if not specs:
        specs = [{"name": "resize_square", "size": config.image_size}]
        if training:
            specs.append({"name": "hflip", "probability": 0.5})
    transforms: list[Callable[[torch.Tensor], torch.Tensor]] = [_build_transform(spec, config.image_size) for spec in specs]
    if config.degradation.enabled and config.degradation.mode != "off":
        transforms.append(SyntheticCapsuleDegradation(config.degradation))
    return Compose(transforms)


def build_condition_for_domain(image: torch.Tensor, config: DomainConfig) -> torch.Tensor:
    """Buduje domyślne RGB+edge+mask dla domeny."""

    return build_condition(image, use_edge=True, use_mask=True)
