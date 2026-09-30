"""Odczyt i zapis cache'u preprocessingu prostokątnych nakładek."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..config import DomainConfig, PIPELINE_ROOT
from .transforms import image_to_tensor


CACHE_VERSION = 1


def cache_layout(domain: DomainConfig) -> tuple[Path, str]:
    """Zwraca katalog i fingerprint cache'u dla domeny oraz progów detektora."""

    detector = {
        "enabled": domain.artifact_removal.enabled,
        "detect_teal": domain.artifact_removal.detect_teal,
        "detect_black": domain.artifact_removal.detect_black,
        "min_area_ratio": domain.artifact_removal.min_area_ratio,
        "max_area_ratio": domain.artifact_removal.max_area_ratio,
        "min_rectangularity": domain.artifact_removal.min_rectangularity,
        "black_rectangularity": domain.artifact_removal.black_rectangularity,
        "padding_fraction": domain.artifact_removal.padding_fraction,
    }
    identity = {
        "version": CACHE_VERSION,
        "root": str(Path(domain.root).resolve()).casefold(),
        "detector": detector,
    }
    fingerprint = hashlib.sha256(_canonical_json(identity)).hexdigest()
    cache_dir = domain.artifact_removal.cache_dir
    if not cache_dir.is_absolute():
        cache_dir = PIPELINE_ROOT / cache_dir
    return cache_dir.resolve() / fingerprint, fingerprint


def image_key(path: Path) -> str:
    """Buduje stabilny identyfikator z absolutnej ścieżki obrazu."""

    normalized = str(Path(path).resolve()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def new_manifest(fingerprint: str) -> dict[str, Any]:
    """Tworzy pusty manifest cache'u."""

    return {"version": CACHE_VERSION, "fingerprint": fingerprint, "entries": {}}


def read_manifest(manifest_path: Path, fingerprint: str, *, missing_ok: bool = False) -> dict[str, Any]:
    """Wczytuje manifest i odrzuca cache o niezgodnym formacie lub progach."""

    if not manifest_path.exists():
        if missing_ok:
            return new_manifest(fingerprint)
        raise FileNotFoundError(
            "Brak preprocessingu prostokątnych nakładek. Uruchom najpierw: "
            "python -m endo_pipeline preprocess-artifacts --config <preprocessing.yaml>"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Nie można odczytać manifestu cache'u: {manifest_path}. Użyj --force.") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest cache'u nie jest mapą: {manifest_path}. Użyj --force.")
    if manifest.get("version") != CACHE_VERSION or manifest.get("fingerprint") != fingerprint:
        raise ValueError(f"Cache preprocessingu ma niezgodną wersję lub konfigurację: {manifest_path}. Użyj --force.")
    if not isinstance(manifest.get("entries"), dict):
        raise ValueError(f"Manifest cache'u ma niepoprawne pole entries: {manifest_path}. Użyj --force.")
    return manifest


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Zapisuje manifest atomowo, by przerwanie procesu nie uszkodziło cache'u."""

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_path.replace(manifest_path)


def source_metadata(path: Path) -> dict[str, Any]:
    """Pobiera metadane pozwalające unieważnić cache po zmianie pliku źródłowego."""

    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def entry_is_current(path: Path, entry: dict[str, Any], cache_dir: Path) -> bool:
    """Sprawdza źródło i pliki obrazu/maski w istniejącym wpisie cache'u."""

    try:
        current = source_metadata(path)
    except OSError:
        return False
    if any(entry.get(key) != value for key, value in current.items()):
        return False
    if not isinstance(entry.get("detected"), bool):
        return False
    if not entry["detected"]:
        return True
    image_name, mask_name = entry.get("image"), entry.get("mask")
    if not isinstance(image_name, str) or not isinstance(mask_name, str):
        return False
    return (cache_dir / image_name).is_file() and (cache_dir / mask_name).is_file()


def validate_manifest_entries(domain: DomainConfig, paths: list[Path]) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Waliduje manifest przed startem loaderów i zwraca wpisy dla próbek."""

    cache_dir, fingerprint = cache_layout(domain)
    manifest = read_manifest(cache_dir / "manifest.json", fingerprint)
    entries: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for path in paths:
        key = image_key(path)
        entry = manifest["entries"].get(key)
        if not isinstance(entry, dict) or not entry_is_current(path, entry, cache_dir):
            missing.append(str(path))
        else:
            entries[key] = entry
    if missing:
        preview = "\n".join(missing[:3])
        raise FileNotFoundError(
            f"Brakuje aktualnego preprocessingu dla {len(missing)} obrazów. "
            "Ponownie uruchom: python -m endo_pipeline preprocess-artifacts "
            "--config <preprocessing.yaml>\nPrzykładowe pliki:\n" + preview
        )
    return cache_dir, entries


def load_cached_image(
    source_path: Path,
    entry: dict[str, Any],
    cache_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Wczytuje oczyszczony obraz z cache'u albo oryginał, jeśli nie miał nakładki."""

    if entry["detected"]:
        image_path = cache_dir / entry["image"]
        mask_path = cache_dir / entry["mask"]
        with Image.open(image_path) as image:
            tensor = image_to_tensor(image.convert("RGB"))
        with Image.open(mask_path) as mask_image:
            mask_array = np.asarray(mask_image.convert("L"), dtype=np.uint8).copy()
        valid_mask = torch.from_numpy(mask_array).unsqueeze(0).gt(0).to(dtype=tensor.dtype)
        return tensor, valid_mask, True

    with Image.open(source_path) as image:
        tensor = image_to_tensor(image.convert("RGB"))
    valid_mask = torch.ones((1, *tensor.shape[-2:]), dtype=tensor.dtype)
    return tensor, valid_mask, False


def _canonical_json(value: dict[str, Any]) -> bytes:
    """Serializuje mapę deterministycznie do fingerprintu."""

    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
