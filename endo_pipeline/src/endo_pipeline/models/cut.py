"""Generator CUT/FastCUT z dostępem do cech dla PatchNCE."""

from __future__ import annotations

import torch
from torch import nn

from .common import ResidualBlock, conv_norm_act


class CUTGenerator(nn.Module):
    """ResUNet-style generator z feature taps dla kontrastowej straty PatchNCE."""

    def __init__(self, in_channels: int = 5, out_channels: int = 3, base_channels: int = 64, res_blocks: int = 4) -> None:
        """Tworzy generator CUT o podanym rozmiarze bazowym."""

        super().__init__()
        c = base_channels
        self.layers = nn.ModuleList(
            [
                conv_norm_act(in_channels, c, 7, 1, 3),
                conv_norm_act(c, c * 2, 4, 2, 1),
                conv_norm_act(c * 2, c * 4, 4, 2, 1),
                conv_norm_act(c * 4, c * 8, 4, 2, 1),
                nn.Sequential(*[ResidualBlock(c * 8) for _ in range(res_blocks)]),
            ]
        )
        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), conv_norm_act(c * 8, c * 4))
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), conv_norm_act(c * 4, c * 2))
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), conv_norm_act(c * 2, c))
        self.head = nn.Sequential(conv_norm_act(c, c), nn.Conv2d(c, out_channels, 7, 1, 3), nn.Tanh())

    def encode(self, x: torch.Tensor, layers: tuple[int, ...]) -> list[torch.Tensor]:
        """Zwraca cechy z wybranych warstw enkodera."""

        features: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in layers:
                features.append(x)
        return features

    def forward(self, x: torch.Tensor, layers: tuple[int, ...] = ()) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Generuje obraz lub obraz wraz z cechami wskazanymi przez ``layers``."""

        features: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in layers:
                features.append(x)
        x = self.up3(x)
        x = self.up2(x)
        x = self.up1(x)
        output = self.head(x)
        return (output, features) if layers else output
