"""Wspólne bloki konwolucyjne dla generatorów."""

from __future__ import annotations

import torch
from torch import nn


def conv_norm_act(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    norm: bool = True,
    activation: str = "silu",
) -> nn.Sequential:
    """Buduje mały blok Conv2d + InstanceNorm + aktywacja."""

    layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm2d(out_channels, affine=True))
    if activation == "silu":
        layers.append(nn.SiLU(inplace=True))
    elif activation == "relu":
        layers.append(nn.ReLU(inplace=True))
    elif activation == "leaky_relu":
        layers.append(nn.LeakyReLU(0.2, inplace=True))
    elif activation != "none":
        raise ValueError(f"Nieznana aktywacja: {activation}")
    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    """Blok residualny zachowujący rozdzielczość cech."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            conv_norm_act(channels, channels),
            conv_norm_act(channels, channels, activation="none"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Zwraca sumę wejścia i przekształconych cech."""

        return x + self.block(x)
