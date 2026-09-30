"""Niskopoziomowe narzędzia treningowe wspólne dla wszystkich modeli."""

from __future__ import annotations

import json
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.utils import make_grid, save_image


def seed_everything(seed: int) -> None:
    """Ustawia seed bibliotek losowych używanych w eksperymencie."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_performance(tf32: bool = True) -> None:
    """Włącza bezpieczne optymalizacje CUDA dla stałego rozmiaru obrazu."""

    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def resolve_device(device: str) -> torch.device:
    """Rozwiązuje ``auto`` na CUDA, jeżeli GPU jest dostępne."""

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def autocast_context(enabled: bool, dtype: str, device: torch.device | None = None):
    """Zwraca kontekst AMP, preferując BF16 na współczesnych kartach NVIDIA."""

    if not enabled or not torch.cuda.is_available() or (device is not None and device.type != "cuda"):
        return nullcontext()
    torch_dtype = torch.bfloat16 if dtype.lower() in {"bf16", "bfloat16"} else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=torch_dtype, enabled=True)


def make_scaler(enabled: bool):
    """Tworzy scaler tylko dla FP16; BF16 nie wymaga skalowania gradientu."""

    return torch.amp.GradScaler("cuda", enabled=enabled and torch.cuda.is_available())


def maybe_compile(module: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Opcjonalnie kompiluje model przez ``torch.compile``.

    Kompilacja jest wyłączona domyślnie, ponieważ pierwsze uruchomienie może
    być długie. Na RTX 5070 warto ją włączyć dopiero po zweryfikowaniu modelu.
    """

    if enabled and hasattr(torch, "compile"):
        return torch.compile(module)
    return module


def unwrap_model(module: torch.nn.Module) -> torch.nn.Module:
    """Zwraca model bazowy spod wrappera ``torch.compile``, jeśli istnieje.

    Checkpoint zapisujemy z nazwami parametrów modelu bazowego. Dzięki temu
    można go później wczytać zarówno w trybie eager, jak i po włączeniu
    kompilacji.
    """

    return getattr(module, "_orig_mod", module)


def experiment_slug(name: str, fallback: str) -> str:
    """Tworzy bezpieczną nazwę katalogu dla eksperymentu."""

    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return slug or fallback


def move_batch(batch: dict[str, Any], device: torch.device, channels_last: bool = False) -> dict[str, Any]:
    """Przenosi tensory batcha na urządzenie, zachowując metadane tekstowe."""

    result: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device, non_blocking=True)
            if channels_last and value.ndim == 4:
                value = value.to(memory_format=torch.channels_last)
        result[key] = value
    return result


def save_json(data: dict[str, Any], path: Path) -> None:
    """Zapisuje słownik w formacie czytelnym dla człowieka."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def save_grid(images: list[torch.Tensor], path: Path, nrow: int) -> None:
    """Zapisuje pionowe wiersze obrazów jako pojedynczy grid."""

    path.parent.mkdir(parents=True, exist_ok=True)
    count = min(nrow, *(image.shape[0] for image in images))
    rows = [((image[:count].clamp(-1, 1) + 1.0) * 0.5) for image in images]
    save_image(make_grid(torch.cat(rows, dim=0), nrow=count, padding=2), path)


class AverageMeter:
    """Prosty akumulator średnich wartości logowanych lossów."""

    def __init__(self) -> None:
        self.values: dict[str, list[float]] = {}

    def update(self, **values: float) -> None:
        """Dodaje skończone wartości do akumulatora."""

        for key, value in values.items():
            if np.isfinite(float(value)):
                self.values.setdefault(key, []).append(float(value))

    def mean(self) -> dict[str, float]:
        """Zwraca średnią dla każdej obserwowanej wartości."""

        return {key: float(np.mean(values)) for key, values in self.values.items() if values}

    def reset(self) -> None:
        """Czyści akumulator."""

        self.values.clear()
