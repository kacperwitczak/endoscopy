"""Datasety obrazowe oparte na katalogach i parach restoration."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from PIL import Image
from torch.utils.data import Dataset

from ..config import DomainConfig, SplitConfig
from .artifact_cache import image_key, load_cached_image, validate_manifest_entries
from .conditions import build_condition
from .degradation import SyntheticCapsuleDegradation
from .transforms import build_image_transform, image_to_tensor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageSample:
    """Pojedynczy obraz domeny wraz z warunkiem i metadanymi."""

    image: torch.Tensor
    condition: torch.Tensor
    path: str
    label: str


class DatasetAdapter(Protocol):
    """Opcjonalny kontrakt dla datasetu o nietypowym formacie plików."""

    def paths(self, config: DomainConfig) -> list[Path]:
        """Zwraca obrazy należące do domeny."""


DATASET_ADAPTERS: dict[str, DatasetAdapter] = {}


def register_dataset_adapter(name: str, adapter: DatasetAdapter) -> None:
    """Rejestruje adapter dla datasetu o nietypowej strukturze."""

    if name in DATASET_ADAPTERS:
        raise ValueError(f"Adapter datasetu już zarejestrowany: {name}")
    DATASET_ADAPTERS[name] = adapter


def list_image_paths(config: DomainConfig) -> list[Path]:
    """Zwraca deterministyczną listę obrazów zgodną z filtrem domeny."""

    if config.adapter:
        try:
            candidates = DATASET_ADAPTERS[config.adapter].paths(config)
        except KeyError as exc:
            raise ValueError(f"Nieznany adapter datasetu: {config.adapter}") from exc
    else:
        root = Path(config.root)
        if not root.exists():
            raise FileNotFoundError(f"Dataset nie istnieje: {root}")
        candidates = [
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

    allowed = {item.lower() for item in config.classes}
    excluded = {item.lower() for item in config.exclude_classes}
    paths: list[Path] = []
    for path in candidates:
        path = Path(path)
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = path.parent.name.lower()
        if allowed and label not in allowed:
            continue
        if label in excluded:
            continue
        if any(str(rule.get("contains", "")) not in str(path) for rule in config.filters if rule.get("contains")):
            continue
        min_bytes = max((int(rule.get("min_bytes", 0)) for rule in config.filters), default=0)
        if min_bytes and path.stat().st_size < min_bytes:
            continue
        paths.append(path)
    paths.sort()
    if config.max_images is not None:
        paths = paths[: config.max_images]
    if not paths:
        location = config.adapter or config.root
        raise FileNotFoundError(f"Nie znaleziono obrazów w: {location}")
    return paths


def split_paths(paths: list[Path], split: str, config: SplitConfig) -> list[Path]:
    """Dzieli ścieżki deterministycznie na train/validation/test."""

    if split == "all":
        return paths
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Nieznany split: {split}")
    shuffled = list(paths)
    random.Random(config.seed).shuffle(shuffled)
    validation_count = int(len(shuffled) * config.validation_fraction)
    test_count = int(len(shuffled) * config.test_fraction)
    if split == "validation":
        return shuffled[:validation_count]
    if split == "test":
        return shuffled[validation_count : validation_count + test_count]
    return shuffled[validation_count + test_count :]


class DomainDataset(Dataset[dict[str, Any]]):
    """Dataset jednej domeny z konfigurowalnymi transformacjami.

    Dataset nie wie, czy obrazy reprezentują Capsule, Hyper-Kvasir czy inny
    zbiór. O tym decyduje ``DomainConfig``.
    """

    def __init__(self, config: DomainConfig, training: bool = True, split: str = "all", split_config: SplitConfig | None = None) -> None:
        """Inicjalizuje dataset i indeksuje pliki tylko raz."""

        self.config = config
        self.training = training
        self.paths = split_paths(list_image_paths(config), split, split_config or SplitConfig())
        self.artifact_cache_dir: Path | None = None
        self.artifact_entries: list[dict[str, Any]] | None = None
        if config.artifact_removal.enabled:
            self.artifact_cache_dir, entries = validate_manifest_entries(config, self.paths)
            self.artifact_entries = [entries[image_key(path)] for path in self.paths]
        self.transform = build_image_transform(config, training)

    def __len__(self) -> int:
        """Zwraca liczbę obrazów w domenie."""

        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Wczytuje obraz, wykonuje transformacje i buduje warunek."""

        path = self.paths[index]
        if self.artifact_entries is not None and self.artifact_cache_dir is not None:
            entry = self.artifact_entries[index]
            tensor, loss_mask, artifact_detected = load_cached_image(
                path,
                entry,
                self.artifact_cache_dir,
            )
        else:
            with Image.open(path) as image:
                tensor = image_to_tensor(image.convert("RGB"))
            loss_mask = torch.ones((1, *tensor.shape[-2:]), dtype=tensor.dtype)
            artifact_detected = False
        tensor, loss_mask = self.transform.apply_with_mask(tensor, loss_mask)
        condition = build_condition(tensor)
        return {
            "image": tensor,
            "condition": condition,
            "loss_mask": loss_mask,
            "artifact_detected": artifact_detected,
            "path": str(path),
            "label": path.parent.name,
        }


class PairedRestorationDataset(Dataset[dict[str, Any]]):
    """Dataset tworzący pary ``degraded -> clean`` z jednej domeny.

    Oryginalny obraz jest zawsze czysty. Degradacja jest wykonywana po
    wczytaniu i może być stosowana do dowolnego datasetu, nie tylko Capsule.
    """

    def __init__(self, config: DomainConfig, training: bool = True, split_config: SplitConfig | None = None, split: str = "all") -> None:
        """Przygotowuje listę czystych obrazów i transformacje geometryczne."""

        self.config = config
        self.training = training
        clean_config = DomainConfig(
            name=config.name,
            root=config.root,
            image_size=config.image_size,
            classes=config.classes,
            exclude_classes=config.exclude_classes,
            max_images=config.max_images,
            transforms=config.transforms,
            filters=config.filters,
            degradation=config.degradation,
            artifact_removal=config.artifact_removal,
        )
        self.clean_dataset = DomainDataset(clean_config, training=training, split=split, split_config=split_config)
        self.degrade = next(
            (transform for transform in self.clean_dataset.transform.transforms if isinstance(transform, SyntheticCapsuleDegradation)),
            None,
        )
        self.clean_dataset.transform.transforms = [
            transform
            for transform in self.clean_dataset.transform.transforms
            if not isinstance(transform, SyntheticCapsuleDegradation)
        ]

    def __len__(self) -> int:
        """Zwraca liczbę obrazów bazowego datasetu."""

        return len(self.clean_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Zwraca czysty target, zdegradowany input i warunek inputu."""

        clean_sample = self.clean_dataset[index]
        clean = clean_sample["image"]
        clean_mask = clean_sample["loss_mask"]
        if self.degrade is not None:
            degraded, input_mask = self.degrade.apply_with_mask(clean, clean_mask)
        else:
            degraded, input_mask = clean, clean_mask
        return {
            "input": degraded,
            "input_condition": build_condition(degraded),
            "input_loss_mask": input_mask,
            "target": clean,
            "target_condition": build_condition(clean),
            "target_loss_mask": clean_mask,
            "artifact_detected": clean_sample["artifact_detected"],
            "path": clean_sample["path"],
            "label": clean_sample["label"],
        }


def seed_worker(worker_id: int) -> None:
    """Ustawia seed bibliotek losowych w procesie DataLoadera."""

    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
