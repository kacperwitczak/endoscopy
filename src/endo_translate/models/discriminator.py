from __future__ import annotations

import torch
from torch import nn


def _maybe_sn(module: nn.Module, use_spectral_norm: bool) -> nn.Module:
    return nn.utils.spectral_norm(module) if use_spectral_norm else module


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator for local endoscopy texture realism."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels
        layers: list[nn.Module] = [
            _maybe_sn(nn.Conv2d(in_channels, c, 4, 2, 1), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
            self._block(c, c * 2, stride=2, use_spectral_norm=use_spectral_norm),
            self._block(c * 2, c * 4, stride=2, use_spectral_norm=use_spectral_norm),
            self._block(c * 4, c * 8, stride=1, use_spectral_norm=use_spectral_norm),
            _maybe_sn(nn.Conv2d(c * 8, 1, 4, 1, 1), use_spectral_norm),
        ]
        self.net = nn.Sequential(*layers)

    @staticmethod
    def _block(in_channels: int, out_channels: int, stride: int, use_spectral_norm: bool) -> nn.Sequential:
        return nn.Sequential(
            _maybe_sn(nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=False), use_spectral_norm),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
