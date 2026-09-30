"""Wspólna infrastruktura i trenery modeli."""

from .gan import GANTrainer
from .diffusion import DiffusionTrainer

__all__ = ["GANTrainer", "DiffusionTrainer"]
