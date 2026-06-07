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
    layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm2d(out_channels, affine=True))
    if activation == "silu":
        layers.append(nn.SiLU(inplace=True))
    elif activation == "leaky_relu":
        layers.append(nn.LeakyReLU(0.2, inplace=True))
    elif activation == "none":
        pass
    else:
        raise ValueError(f"Unsupported activation: {activation}")
    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            conv_norm_act(channels, channels),
            conv_norm_act(channels, channels, activation="none"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CUTGenerator(nn.Module):
    """ResUNet-style generator with feature taps for PatchNCE."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 3,
        base_channels: int = 64,
        res_blocks: int = 4,
    ) -> None:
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
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv_norm_act(c * 8, c * 4),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv_norm_act(c * 4, c * 2),
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv_norm_act(c * 2, c),
        )
        self.head = nn.Sequential(conv_norm_act(c, c), nn.Conv2d(c, out_channels, 7, 1, 3), nn.Tanh())

    def encode(self, x: torch.Tensor, layers: tuple[int, ...]) -> list[torch.Tensor]:
        feats: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in layers:
                feats.append(x)
        return feats

    def forward(self, x: torch.Tensor, layers: tuple[int, ...] = ()) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        feats: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in layers:
                feats.append(x)
        x = self.up3(x)
        if 5 in layers:
            feats.append(x)
        x = self.up2(x)
        if 6 in layers:
            feats.append(x)
        x = self.up1(x)
        if 7 in layers:
            feats.append(x)
        out = self.head(x)
        if layers:
            return out, feats
        return out


def _maybe_sn(module: nn.Module, use_spectral_norm: bool) -> nn.Module:
    return nn.utils.spectral_norm(module) if use_spectral_norm else module


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 64, use_spectral_norm: bool = True) -> None:
        super().__init__()
        c = base_channels
        self.net = nn.Sequential(
            _maybe_sn(nn.Conv2d(in_channels, c, 4, 2, 1), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
            self._block(c, c * 2, 2, use_spectral_norm),
            self._block(c * 2, c * 4, 2, use_spectral_norm),
            self._block(c * 4, c * 8, 1, use_spectral_norm),
            _maybe_sn(nn.Conv2d(c * 8, 1, 4, 1, 1), use_spectral_norm),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int, stride: int, use_spectral_norm: bool) -> nn.Sequential:
        return nn.Sequential(
            _maybe_sn(nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=False), use_spectral_norm),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
