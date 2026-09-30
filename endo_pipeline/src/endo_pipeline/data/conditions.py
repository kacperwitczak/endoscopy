"""Budowanie kanałów warunkujących na podstawie obrazu.

Kanały są przechowywane w jednym tensorze ``[C, H, W]``. Pierwsze trzy
kanały to RGB w zakresie ``[-1, 1]``. Kolejne kanały mają zakres ``[0, 1]``
i opisują strukturę obrazu.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def to_unit(image: torch.Tensor) -> torch.Tensor:
    """Konwertuje obraz z kontraktu pipeline ``[-1, 1]`` do ``[0, 1]``.

    Wszystkie obrazy w nowym pipeline są normalizowane w momencie odczytu.
    Nie wykonujemy tu dynamicznego ``min()`` na GPU: taki test wymuszałby
    synchronizację urządzenia i ostrzegał przy obrazie mającym gradient.
    """

    return (image + 1.0) * 0.5


def field_mask(image: torch.Tensor, threshold: float = 0.045) -> torch.Tensor:
    """Szacuje maskę pola widzenia na podstawie jasności obrazu.

    Jest to heurystyka, a nie segmentacja anatomiczna. Służy do ograniczenia
    strat strukturalnych poza aktywnym polem obrazu.
    """

    unit = to_unit(image).unsqueeze(0) if image.ndim == 3 else to_unit(image)
    gray = 0.299 * unit[:, 0:1] + 0.587 * unit[:, 1:2] + 0.114 * unit[:, 2:3]
    mask = (gray > threshold).float()
    mask = F.max_pool2d(mask, kernel_size=9, stride=1, padding=4)
    mask = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=7, stride=1, padding=3)
    return mask if image.ndim == 4 else mask.squeeze(0)


def soft_edge_map(image: torch.Tensor) -> torch.Tensor:
    """Oblicza znormalizowaną mapę krawędzi Sobela."""

    batched = image.ndim == 4
    unit = to_unit(image) if batched else to_unit(image).unsqueeze(0)
    gray = 0.299 * unit[:, 0:1] + 0.587 * unit[:, 1:2] + 0.114 * unit[:, 2:3]
    kernel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=gray.dtype,
        device=gray.device,
    ).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(-1, -2)
    gx = F.conv2d(gray, kernel_x, padding=1)
    gy = F.conv2d(gray, kernel_y, padding=1)
    edge = torch.sqrt(gx.square() + gy.square() + 1e-8)
    edge = edge / edge.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return edge if batched else edge.squeeze(0)


def build_condition(
    image: torch.Tensor,
    use_edge: bool = True,
    use_mask: bool = True,
    use_depth_proxy: bool = False,
) -> torch.Tensor:
    """Buduje tensor ``RGB + edge + mask + opcjonalny depth proxy``.

    ``depth proxy`` jest celowo nazwany proxy: obecnie jest dopełnieniem mapy
    krawędzi, a nie wynikiem modelu głębi.
    """

    channels = [image]
    edge = soft_edge_map(image) if use_edge or use_depth_proxy else None
    if use_edge:
        channels.append(edge)
    if use_mask:
        channels.append(field_mask(image))
    if use_depth_proxy:
        channels.append(1.0 - edge)
    return torch.cat(channels, dim=0 if image.ndim == 3 else 1)
