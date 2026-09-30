"""Wykrywanie i neutralizowanie prostokątnych nakładek na obrazach.

Obsługiwane są turkusowe pola oraz jednolicie czarne prostokąty w dolnych
narożnikach. Zamiast usuwać próbkę, moduł wypełnia wykryty obszar pikselami
przewidywanymi z jego górnej i wewnętrznej krawędzi. Zwracana maska ma wartość
1 poza obszarem niepewnym i 0 tam, gdzie funkcje strat powinny go pominąć.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import ArtifactRemovalConfig


@dataclass(frozen=True)
class ArtifactResult:
    """Oczyszczony obraz, maska wiarygodnych pikseli i flaga detekcji."""

    image: torch.Tensor
    valid_mask: torch.Tensor
    detected: bool


def remove_corner_artifacts(image: torch.Tensor, config: ArtifactRemovalConfig) -> ArtifactResult:
    """Wykrywa dolne narożne panele i zastępuje je prostą interpolacją.

    ``image`` to RGB ``[3, H, W]`` w zakresie ``[-1, 1]``. Detekcja jest
    celowo ograniczona do narożników, by nie interpretować turkusowych
    elementów obrazu endoskopowego jako nakładki.
    """

    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Usuwanie nakładek wymaga tensora RGB o kształcie [3, H, W].")
    _, height, width = image.shape
    valid = torch.ones((1, height, width), dtype=image.dtype, device=image.device)
    if not config.enabled:
        return ArtifactResult(image=image, valid_mask=valid, detected=False)

    unit = (image.detach().float().clamp(-1, 1) + 1.0) * 0.5
    red, green, blue = unit.unbind(dim=0)
    teal = (
        (green >= 0.08)
        & (blue >= 0.08)
        & ((green - red) >= 0.025)
        & ((blue - red) >= 0.025)
    )
    dark_neutral = (unit.amax(dim=0) <= 0.055) & ((unit.amax(dim=0) - unit.amin(dim=0)) <= 0.035)

    candidates: list[tuple[int, int, int, int, float]] = []
    for side in ("left", "right"):
        x_start = 0 if side == "left" else width // 2
        x_end = width // 2 if side == "left" else width
        y_start = height // 2
        side_candidates: list[tuple[int, int, int, int, float]] = []
        for color_mask, enabled, minimum_density in (
            (teal, config.detect_teal, config.min_rectangularity),
            (dark_neutral, config.detect_black, config.black_rectangularity),
        ):
            if not enabled:
                continue
            local = color_mask[y_start:, x_start:x_end]
            coordinates = torch.nonzero(local, as_tuple=False)
            if coordinates.numel() == 0:
                continue
            y0 = int(coordinates[:, 0].min()) + y_start
            y1 = int(coordinates[:, 0].max()) + y_start + 1
            local_x0 = int(coordinates[:, 1].min())
            local_x1 = int(coordinates[:, 1].max()) + 1
            x0, x1 = local_x0 + x_start, local_x1 + x_start
            box_width, box_height = x1 - x0, y1 - y0
            box_area = box_width * box_height
            area_ratio = box_area / max(1, height * width)
            density = coordinates.shape[0] / max(1, box_area)
            minimum_side = max(6, int(min(height, width) * 0.04))
            anchored = y1 >= int(height * 0.85)
            if side == "left":
                anchored = anchored and x0 <= int(width * 0.08)
            else:
                anchored = anchored and x1 >= int(width * 0.92)
            if (
                anchored
                and box_width >= minimum_side
                and box_height >= minimum_side
                and config.min_area_ratio <= area_ratio <= config.max_area_ratio
                and density >= minimum_density
            ):
                # Wybieramy mocniejszy kandydat, jeśli w narożniku leżą oba kolory.
                side_candidates.append((x0, y0, x1, y1, density * area_ratio))
        if side_candidates:
            candidates.append(max(side_candidates, key=lambda item: item[4]))

    if not candidates:
        return ArtifactResult(image=image, valid_mask=valid, detected=False)

    cleaned = image.clone()
    padding = round(max(height, width) * config.padding_fraction)
    for x0, y0, x1, y1, _ in sorted(candidates, key=lambda item: item[4], reverse=True):
        x0 = max(0, x0 - padding)
        y0 = max(0, y0 - padding)
        x1 = min(width, x1 + padding)
        y1 = min(height, y1 + padding)
        _fill_from_adjacent_edges(cleaned, x0, y0, x1, y1)
        valid[:, y0:y1, x0:x1] = 0
    return ArtifactResult(image=cleaned, valid_mask=valid, detected=True)


def _fill_from_adjacent_edges(image: torch.Tensor, x0: int, y0: int, x1: int, y1: int) -> None:
    """Interpoluje prostokąt między jego górną i wewnętrzną krawędzią."""

    _, height, width = image.shape
    patch_height, patch_width = y1 - y0, x1 - x0
    if patch_height <= 0 or patch_width <= 0:
        return

    # Panele są wykrywane przy krawędzi obrazu; jako dane kontekstowe służą
    # więc górna krawędź i ta skierowana do środka kadru.
    top_y = max(0, y0 - 1)
    top = image[:, top_y : top_y + 1, x0:x1].expand(-1, patch_height, -1)
    rows = torch.arange(1, patch_height + 1, device=image.device, dtype=image.dtype).view(1, patch_height, 1)
    if x0 <= width // 2:
        side_x = min(width - 1, x1)
        side = image[:, y0:y1, side_x : side_x + 1].expand(-1, -1, patch_width)
        columns = torch.arange(patch_width, 0, -1, device=image.device, dtype=image.dtype).view(1, 1, patch_width)
    else:
        side_x = max(0, x0 - 1)
        side = image[:, y0:y1, side_x : side_x + 1].expand(-1, -1, patch_width)
        columns = torch.arange(1, patch_width + 1, device=image.device, dtype=image.dtype).view(1, 1, patch_width)
    top_weight = rows.reciprocal()
    side_weight = columns.reciprocal()
    image[:, y0:y1, x0:x1] = (top * top_weight + side * side_weight) / (top_weight + side_weight)
