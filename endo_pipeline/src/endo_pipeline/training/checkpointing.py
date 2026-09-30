"""Zapisywanie i wczytywanie stanu eksperymentu."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    """Pobiera stan RNG Python, NumPy, CPU i CUDA."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Przywraca wcześniej zapisany stan RNG."""

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Zapisuje checkpoint i tworzy brakujące katalogi."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    """Wczytuje lokalny checkpoint na wskazane urządzenie.

    Checkpoint pipeline'u zawiera nie tylko wagi, ale też konfigurację oraz
    stany generatorów losowych. Dlatego jawnie wyłączamy tryb ``weights_only``
    wprowadzony jako domyślny w PyTorch 2.6. Należy ładować wyłącznie pliki,
    którym ufamy, ponieważ pełny unpickling może wykonywać kod zapisany w pliku.
    """

    return torch.load(path, map_location=device, weights_only=False)
