"""Prosty rejestr modeli bez rozbudowanego systemu pluginów."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch.nn as nn

from ..config import ExperimentConfig
from .cut import CUTGenerator
from .diffusion import ControlledDenoiserUNet, DenoiserUNet
from .gan import PatchDiscriminator, ResUNetGenerator


MODEL_REGISTRY: dict[str, Callable[[ExperimentConfig], nn.Module | tuple[nn.Module, ...]]] = {}


def register_model(name: str) -> Callable[[Callable[[ExperimentConfig], nn.Module | tuple[nn.Module, ...]]], Callable[[ExperimentConfig], nn.Module | tuple[nn.Module, ...]]]:
    """Rejestruje fabrykę pod nazwą używaną w YAML."""

    def decorator(factory: Callable[[ExperimentConfig], nn.Module | tuple[nn.Module, ...]]):
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model już zarejestrowany: {name}")
        MODEL_REGISTRY[name] = factory
        return factory

    return decorator


@register_model("gan")
def _build_gan(config: ExperimentConfig) -> tuple[nn.Module, nn.Module]:
    """Buduje generator i discriminator obecnego jednokierunkowego GAN."""

    params = config.model.params
    generator = ResUNetGenerator(
        in_channels=int(params.get("in_channels", 5)),
        out_channels=int(params.get("out_channels", 3)),
        base_channels=int(params.get("base_channels", 64)),
        res_blocks=int(params.get("res_blocks", 4)),
    )
    discriminator = PatchDiscriminator(
        in_channels=int(params.get("out_channels", 3)),
        base_channels=int(params.get("discriminator_base_channels", 64)),
        spectral_norm=bool(params.get("spectral_norm", True)),
    )
    return generator, discriminator


@register_model("cut")
@register_model("fastcut")
def _build_cut(config: ExperimentConfig) -> tuple[nn.Module, nn.Module]:
    """Buduje generator CUT/FastCUT i wspólny PatchGAN."""

    params = config.model.params
    generator = CUTGenerator(
        in_channels=int(params.get("in_channels", 5)),
        out_channels=int(params.get("out_channels", 3)),
        base_channels=int(params.get("base_channels", 64)),
        res_blocks=int(params.get("res_blocks", 4)),
    )
    discriminator = PatchDiscriminator(
        in_channels=int(params.get("out_channels", 3)),
        base_channels=int(params.get("discriminator_base_channels", 64)),
        spectral_norm=bool(params.get("spectral_norm", True)),
    )
    return generator, discriminator


@register_model("diffusion_target")
def _build_diffusion(config: ExperimentConfig) -> nn.Module:
    """Buduje denoiser zwykłej dyfuzji target-domain."""

    params = config.model.params
    return DenoiserUNet(
        base_channels=int(params.get("base_channels", 64)),
        res_blocks=int(params.get("res_blocks", 2)),
    )


@register_model("diffusion_restoration")
def _build_restoration(config: ExperimentConfig) -> nn.Module:
    """Buduje denoiser z gałęzią warunkującą dla restoration."""

    params = config.model.params
    return ControlledDenoiserUNet(
        control_channels=int(params.get("control_channels", 2)),
        base_channels=int(params.get("base_channels", 64)),
        res_blocks=int(params.get("res_blocks", 2)),
    )


def build_model(config: ExperimentConfig) -> nn.Module | tuple[nn.Module, ...]:
    """Buduje model zarejestrowany w konfiguracji eksperymentu."""

    try:
        return MODEL_REGISTRY[config.model.name](config)
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Nieznany model {config.model.name!r}. Dostępne: {available}") from exc
