"""Funkcje strat współdzielone przez modele pipeline'u."""

from .adversarial import GANLoss
from .patchnce import PatchNCELoss
from .structural import EdgeConsistencyLoss, LowFrequencyColorLoss, ReconstructionLoss, TargetColorStatsLoss, TotalVariationLoss, masked_l1, masked_mse

__all__ = [
    "GANLoss",
    "PatchNCELoss",
    "EdgeConsistencyLoss",
    "LowFrequencyColorLoss",
    "ReconstructionLoss",
    "TargetColorStatsLoss",
    "TotalVariationLoss",
    "masked_l1",
    "masked_mse",
]
