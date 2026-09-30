"""Modele dostępne w nowym pipeline'ie."""

from .cut import CUTGenerator
from .diffusion import ControlledDenoiserUNet, DDPMScheduler, DenoiserUNet
from .gan import PatchDiscriminator, ResUNetGenerator
from .registry import build_model, register_model

__all__ = [
    "CUTGenerator",
    "ControlledDenoiserUNet",
    "DDPMScheduler",
    "DenoiserUNet",
    "PatchDiscriminator",
    "ResUNetGenerator",
    "build_model",
    "register_model",
]
