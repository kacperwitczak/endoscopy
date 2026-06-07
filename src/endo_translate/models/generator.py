from __future__ import annotations

import torch
from torch import nn

from .blocks import DownBlock, ResidualBlock, UpBlock, conv_norm_act


class ResUNetGenerator(nn.Module):
    """U-Net generator with residual bottleneck for structure-preserving translation."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 3,
        base_channels: int = 64,
        res_blocks: int = 4,
    ) -> None:
        super().__init__()
        c = base_channels
        self.stem = conv_norm_act(in_channels, c, 7, 1, 3)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.down3 = DownBlock(c * 4, c * 8)
        self.bottleneck = nn.Sequential(*[ResidualBlock(c * 8) for _ in range(res_blocks)])
        self.up3 = UpBlock(c * 8, c * 4, c * 4)
        self.up2 = UpBlock(c * 4, c * 2, c * 2)
        self.up1 = UpBlock(c * 2, c, c)
        self.head = nn.Sequential(
            conv_norm_act(c, c, 3, 1, 1),
            nn.Conv2d(c, out_channels, 7, 1, 3),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        x = self.down3(s2)
        x = self.bottleneck(x)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)
        return self.head(x)
