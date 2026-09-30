"""Offline preprocessing, które nie powinno obciążać pętli treningowej."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from .config import DomainConfig, PreprocessingConfig
from .data.artifact_cache import (
    cache_layout,
    entry_is_current,
    image_key,
    new_manifest,
    read_manifest,
    save_manifest,
    source_metadata,
)
from .data.artifacts import remove_corner_artifacts
from .data.datasets import list_image_paths
from .data.transforms import image_to_tensor


def preprocess_artifacts(
    config: PreprocessingConfig,
    dataset_selection: list[str] | None = None,
    force: bool = False,
) -> dict[str, dict[str, int | bool]]:
    """Wykrywa nakładki raz i zapisuje obrazy/maski do cache'u na dysku.

    Przetwarzane są tylko domeny z włączonym ``artifact_removal``. Obrazy
    źródłowe pozostają nietknięte, a losowe augmentacje/degradacje nie są
    cache'owane i nadal powstają podczas treningu.
    """

    selected = list(config.datasets) if not dataset_selection else dataset_selection
    unknown = sorted(set(selected) - set(config.datasets))
    if unknown:
        raise ValueError(f"Nieznane datasety w configu preprocessingu: {', '.join(unknown)}")
    results: dict[str, dict[str, int | bool]] = {}
    for dataset_name in selected:
        domain: DomainConfig = config.datasets[dataset_name]
        results[dataset_name] = _preprocess_domain(dataset_name, domain, force)
    return results


def _preprocess_domain(domain_name: str, domain: DomainConfig, force: bool) -> dict[str, int | bool]:
    """Buduje lub aktualizuje cache jednej domeny."""

    if not domain.artifact_removal.enabled:
        return {"enabled": False, "images": 0, "processed": 0, "reused": 0, "detected": 0}

    paths = list_image_paths(domain)
    cache_dir, fingerprint = cache_layout(domain)
    manifest_path = cache_dir / "manifest.json"
    if force:
        try:
            manifest = read_manifest(manifest_path, fingerprint, missing_ok=True)
        except ValueError:
            manifest = new_manifest(fingerprint)
    else:
        manifest = read_manifest(manifest_path, fingerprint, missing_ok=True)

    processed = 0
    reused = 0
    detected_total = 0
    for path in tqdm(paths, desc=f"Preprocessing {domain_name}", unit="img"):
        key = image_key(path)
        previous = manifest["entries"].get(key)
        if not force and isinstance(previous, dict) and entry_is_current(path, previous, cache_dir):
            reused += 1
            detected_total += int(previous["detected"])
            continue

        with Image.open(path) as source_image:
            image = image_to_tensor(source_image.convert("RGB"))
        result = remove_corner_artifacts(image, domain.artifact_removal)
        entry: dict[str, Any] = {**source_metadata(path), "detected": result.detected}
        if result.detected:
            image_relative = Path("images") / f"{key}.png"
            mask_relative = Path("masks") / f"{key}.png"
            _save_png(cache_dir / image_relative, _image_to_uint8(result.image))
            _save_png(cache_dir / mask_relative, _mask_to_uint8(result.valid_mask))
            entry.update({"image": image_relative.as_posix(), "mask": mask_relative.as_posix()})
            detected_total += 1
        else:
            entry.update({"image": None, "mask": None})
        manifest["entries"][key] = entry
        processed += 1

    save_manifest(manifest_path, manifest)
    return {
        "enabled": True,
        "images": len(paths),
        "processed": processed,
        "reused": reused,
        "detected": detected_total,
    }


def _image_to_uint8(image) -> np.ndarray:
    """Konwertuje tensor RGB [-1,1] do bezstratnego 8-bitowego PNG."""

    array = ((image.detach().cpu().clamp(-1, 1) + 1.0) * 127.5).round().byte()
    return array.permute(1, 2, 0).numpy()


def _mask_to_uint8(mask) -> np.ndarray:
    """Konwertuje maskę wiarygodności do jednokanałowego PNG 0/255."""

    return (mask.detach().cpu().squeeze(0).numpy() > 0.5).astype(np.uint8) * 255


def _save_png(path: Path, array: np.ndarray) -> None:
    """Zapisuje PNG atomowo; pliki tymczasowe nie są widoczne w manifeście."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.stem}.tmp.png")
    mode = "RGB" if array.ndim == 3 else "L"
    Image.fromarray(array, mode=mode).save(temporary_path, format="PNG")
    temporary_path.replace(path)
