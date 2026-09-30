"""Datamodule dla treningu unpaired, target-only i paired."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..config import DataConfig, DomainConfig
from .datasets import DomainDataset, PairedRestorationDataset, seed_worker


def _loader(dataset: Any, data_config: DataConfig, training: bool) -> DataLoader:
    """Buduje DataLoader z bezpiecznymi ustawieniami dla GPU."""

    workers = data_config.num_workers
    return DataLoader(
        dataset,
        batch_size=data_config.batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=data_config.pin_memory and torch.cuda.is_available(),
        persistent_workers=data_config.persistent_workers and workers > 0,
        drop_last=data_config.drop_last and training and len(dataset) >= data_config.batch_size,
        worker_init_fn=seed_worker,
    )


class UnpairedDataModule:
    """Łączy dwa niezależne datasety w epokę treningu unpaired.

    Długość epoki wynika z większego loadera. Mniejszy loader jest cyklicznie
    restartowany, aby każdy krok zawierał source i target.
    """

    def __init__(self, config: DataConfig, training: bool = True) -> None:
        """Tworzy loadery source i target."""

        self.config = config
        split = "train" if training else "test"
        self.source_dataset = DomainDataset(config.source, training=training, split=split, split_config=config.split)
        self.target_dataset = DomainDataset(config.target, training=training, split=split, split_config=config.split)
        self.source_loader = _loader(self.source_dataset, config, training)
        self.target_loader = _loader(self.target_dataset, config, training)

    def __len__(self) -> int:
        """Zwraca liczbę kroków w jednej epoce."""

        return max(len(self.source_loader), len(self.target_loader))

    def train_batches(self) -> Iterator[dict[str, Any]]:
        """Iteruje po source i target, cyklicznie odtwarzając mniejszy loader."""

        source_iter = iter(self.source_loader)
        target_iter = iter(self.target_loader)
        for _ in range(len(self)):
            try:
                source = next(source_iter)
            except StopIteration:
                source_iter = iter(self.source_loader)
                source = next(source_iter)
            try:
                target = next(target_iter)
            except StopIteration:
                target_iter = iter(self.target_loader)
                target = next(target_iter)
            yield {
                "source": source["image"],
                "source_condition": source["condition"],
                "source_loss_mask": source["loss_mask"],
                "source_path": source["path"],
                "source_label": source["label"],
                "target": target["image"],
                "target_condition": target["condition"],
                "target_loss_mask": target["loss_mask"],
                "target_path": target["path"],
                "target_label": target["label"],
            }


class TargetDiffusionDataModule:
    """Datamodule dyfuzji uczonej wyłącznie na domenie target."""

    def __init__(self, config: DataConfig, training: bool = True) -> None:
        """Tworzy loader target; source nie jest ładowany do treningu."""

        split = "train" if training else "test"
        self.dataset = DomainDataset(config.target, training=training, split=split, split_config=config.split)
        self.loader = _loader(self.dataset, config, training)

    def __len__(self) -> int:
        """Zwraca liczbę batchy targetu."""

        return len(self.loader)

    def train_batches(self) -> Iterator[dict[str, Any]]:
        """Zwraca batchy w formacie oczekiwanym przez diffusion trainer."""

        for batch in self.loader:
            yield {
                "target": batch["image"],
                "target_condition": batch["condition"],
                "target_loss_mask": batch["loss_mask"],
                "target_path": batch["path"],
                "target_label": batch["label"],
            }


class PairedRestorationDataModule:
    """Datamodule dla rekonstrukcji czystego obrazu z degradacji."""

    def __init__(self, config: DataConfig, domain: str = "target", training: bool = True) -> None:
        """Buduje paired dataset z wybranej domeny source albo target."""

        domain_config: DomainConfig = getattr(config, domain)
        self.dataset = PairedRestorationDataset(
            domain_config,
            training=training,
            split_config=config.split,
            split="train" if training else "test",
        )
        self.loader = _loader(self.dataset, config, training)

    def __len__(self) -> int:
        """Zwraca liczbę batchy par restoration."""

        return len(self.loader)

    def train_batches(self) -> Iterator[dict[str, Any]]:
        """Zwraca zdegradowany input i czysty target."""

        for batch in self.loader:
            yield {
                **batch,
                "source": batch["input"],
                "source_condition": batch["input_condition"],
                "source_loss_mask": batch["input_loss_mask"],
                "target_loss_mask": batch["target_loss_mask"],
                "target_path": batch["path"],
                "target_label": batch["label"],
            }
