"""Modele generatora i PatchGAN dla jednokierunkowej translacji."""

from __future__ import annotations

import torch
from torch import nn

from .common import ResidualBlock, conv_norm_act


class ResUNetGenerator(nn.Module):
    """Generator zachowujący strukturę source przez skip connections."""

    def __init__(self, in_channels: int = 5, out_channels: int = 3, base_channels: int = 64, res_blocks: int = 4) -> None:
        """Tworzy generator RGB z warunkiem strukturalnym."""

        super().__init__()
        c = base_channels
        self.stem = conv_norm_act(in_channels, c, 7, 1, 3)
        self.down1 = nn.Sequential(conv_norm_act(c, c * 2, 4, 2, 1), conv_norm_act(c * 2, c * 2))
        self.down2 = nn.Sequential(conv_norm_act(c * 2, c * 4, 4, 2, 1), conv_norm_act(c * 4, c * 4))
        self.down3 = nn.Sequential(conv_norm_act(c * 4, c * 8, 4, 2, 1), conv_norm_act(c * 8, c * 8))
        self.bottleneck = nn.Sequential(*[ResidualBlock(c * 8) for _ in range(res_blocks)])
        self.up3 = self._up(c * 8, c * 4, c * 4)
        self.up2 = self._up(c * 4, c * 2, c * 2)
        self.up1 = self._up(c * 2, c, c)
        self.head = nn.Sequential(conv_norm_act(c, c), nn.Conv2d(c, out_channels, 7, 1, 3), nn.Tanh())

    @staticmethod
    def _up(in_channels: int, skip_channels: int, out_channels: int) -> nn.Module:
        return _UpBlock(in_channels, skip_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generuje obraz RGB w zakresie ``[-1, 1]``."""

        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        h = self.bottleneck(self.down3(s2))
        h = self.up3(h, s2)
        h = self.up2(h, s1)
        h = self.up1(h, s0)
        return self.head(h)


class _UpBlock(nn.Module):
    """Wewnętrzny blok upsampling + skip connection."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), conv_norm_act(in_channels, out_channels))
        self.fuse = conv_norm_act(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


def _spectral_norm(module: nn.Module, enabled: bool) -> nn.Module:
    return nn.utils.spectral_norm(module) if enabled else module


class PatchDiscriminator(nn.Module):
    """PatchGAN oceniający lokalny realizm domeny target."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64, spectral_norm: bool = True) -> None:
        """Tworzy dyskryminator zwracający mapę ocen, a nie jedną wartość."""

        super().__init__()
        c = base_channels
        self.net = nn.Sequential(
            _spectral_norm(nn.Conv2d(in_channels, c, 4, 2, 1), spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
            self._block(c, c * 2, 2, spectral_norm),
            self._block(c * 2, c * 4, 2, spectral_norm),
            self._block(c * 4, c * 8, 1, spectral_norm),
            _spectral_norm(nn.Conv2d(c * 8, 1, 4, 1, 1), spectral_norm),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int, stride: int, spectral_norm: bool) -> nn.Sequential:
        return nn.Sequential(
            _spectral_norm(nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=False), spectral_norm),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Zwraca patch-level prediction."""

        return self.net(x)
