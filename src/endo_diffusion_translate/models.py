from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def sinusoidal_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    scale = math.log(10000) / max(half - 1, 1)
    freqs = torch.exp(torch.arange(half, device=timestep.device, dtype=torch.float32) * -scale)
    args = timestep.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class TimeBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
        self.norm1 = group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.norm2 = group_norm(out_channels)
        self.time = nn.Linear(time_channels, out_channels)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, stride)
            if in_channels != out_channels or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(time).unsqueeze(-1).unsqueeze(-1)
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class DenoiserUNet(nn.Module):
    """Target-domain DDPM denoiser trained only on Hyper-Kvasir images."""

    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 64,
        res_blocks: int = 2,
        time_channels: int = 256,
    ) -> None:
        super().__init__()
        c = base_channels
        self.time_channels = time_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(time_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.stem = TimeBlock(image_channels, c, time_channels)
        self.down1 = TimeBlock(c, c * 2, time_channels, stride=2)
        self.down2 = TimeBlock(c * 2, c * 4, time_channels, stride=2)
        self.down3 = TimeBlock(c * 4, c * 8, time_channels, stride=2)
        self.mid = nn.ModuleList([TimeBlock(c * 8, c * 8, time_channels) for _ in range(res_blocks)])
        self.up3 = TimeBlock(c * 8 + c * 4, c * 4, time_channels)
        self.up2 = TimeBlock(c * 4 + c * 2, c * 2, time_channels)
        self.up1 = TimeBlock(c * 2 + c, c, time_channels)
        self.head = nn.Sequential(group_norm(c), nn.SiLU(), nn.Conv2d(c, image_channels, 3, 1, 1))

    def forward(self, image: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        time = self.time_mlp(sinusoidal_embedding(timestep, self.time_channels))
        s0 = self.stem(image, time)
        s1 = self.down1(s0, time)
        s2 = self.down2(s1, time)
        x = self.down3(s2, time)
        for block in self.mid:
            x = block(x, time)
        x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up3(torch.cat([x, s2], dim=1), time)
        x = F.interpolate(x, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, s1], dim=1), time)
        x = F.interpolate(x, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, s0], dim=1), time)
        return self.head(x)


def zero_module(module: nn.Module) -> nn.Module:
    for param in module.parameters():
        nn.init.zeros_(param)
    return module


class ControlledDenoiserUNet(nn.Module):
    """DDPM denoiser with a ControlNet-style structure branch.

    The control input should contain structural channels only, for example edge map
    and field-of-view mask, not the RGB source image.
    """

    def __init__(
        self,
        control_channels: int = 2,
        image_channels: int = 3,
        base_channels: int = 64,
        res_blocks: int = 2,
        time_channels: int = 256,
    ) -> None:
        super().__init__()
        c = base_channels
        self.time_channels = time_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(time_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )

        self.stem = TimeBlock(image_channels, c, time_channels)
        self.down1 = TimeBlock(c, c * 2, time_channels, stride=2)
        self.down2 = TimeBlock(c * 2, c * 4, time_channels, stride=2)
        self.down3 = TimeBlock(c * 4, c * 8, time_channels, stride=2)
        self.mid = nn.ModuleList([TimeBlock(c * 8, c * 8, time_channels) for _ in range(res_blocks)])
        self.up3 = TimeBlock(c * 8 + c * 4, c * 4, time_channels)
        self.up2 = TimeBlock(c * 4 + c * 2, c * 2, time_channels)
        self.up1 = TimeBlock(c * 2 + c, c, time_channels)
        self.head = nn.Sequential(group_norm(c), nn.SiLU(), nn.Conv2d(c, image_channels, 3, 1, 1))

        self.control_stem = TimeBlock(control_channels, c, time_channels)
        self.control_down1 = TimeBlock(c, c * 2, time_channels, stride=2)
        self.control_down2 = TimeBlock(c * 2, c * 4, time_channels, stride=2)
        self.control_down3 = TimeBlock(c * 4, c * 8, time_channels, stride=2)
        self.control_mid = nn.ModuleList([TimeBlock(c * 8, c * 8, time_channels) for _ in range(res_blocks)])
        self.control_zero0 = zero_module(nn.Conv2d(c, c, 1))
        self.control_zero1 = zero_module(nn.Conv2d(c * 2, c * 2, 1))
        self.control_zero2 = zero_module(nn.Conv2d(c * 4, c * 4, 1))
        self.control_zero3 = zero_module(nn.Conv2d(c * 8, c * 8, 1))

    def load_denoiser_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        own_state = self.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in own_state and own_state[key].shape == value.shape
        }
        self.load_state_dict(compatible, strict=False)

    def control_features(self, control: torch.Tensor, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c0 = self.control_stem(control, time)
        c1 = self.control_down1(c0, time)
        c2 = self.control_down2(c1, time)
        c3 = self.control_down3(c2, time)
        for block in self.control_mid:
            c3 = block(c3, time)
        return (
            self.control_zero0(c0),
            self.control_zero1(c1),
            self.control_zero2(c2),
            self.control_zero3(c3),
        )

    def forward(self, image: torch.Tensor, timestep: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        time = self.time_mlp(sinusoidal_embedding(timestep, self.time_channels))
        c0, c1, c2, c3 = self.control_features(control, time)

        s0 = self.stem(image, time) + c0
        s1 = self.down1(s0, time) + c1
        s2 = self.down2(s1, time) + c2
        x = self.down3(s2, time) + c3
        for block in self.mid:
            x = block(x, time)
        x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up3(torch.cat([x, s2], dim=1), time)
        x = F.interpolate(x, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, s1], dim=1), time)
        x = F.interpolate(x, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, s0], dim=1), time)
        return self.head(x)


class DDPMScheduler(nn.Module):
    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> None:
        super().__init__()
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        self.timesteps = timesteps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("sqrt_alpha_cumprod", torch.sqrt(alpha_cumprod))
        self.register_buffer("sqrt_one_minus_alpha_cumprod", torch.sqrt(1.0 - alpha_cumprod))

    def _extract(self, values: torch.Tensor, timestep: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        return values.gather(0, timestep).view(-1, *([1] * (len(shape) - 1)))

    def add_noise(self, clean: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, timestep, clean.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alpha_cumprod, timestep, clean.shape)
        return sqrt_alpha * clean + sqrt_one_minus * noise

    def step(self, noise_pred: torch.Tensor, timestep: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        beta = self._extract(self.betas, timestep, sample.shape)
        alpha = self._extract(self.alphas, timestep, sample.shape)
        alpha_cumprod = self._extract(self.alpha_cumprod, timestep, sample.shape)
        mean = (sample - beta * noise_pred / torch.sqrt(1.0 - alpha_cumprod).clamp_min(1e-6)) / torch.sqrt(alpha)
        noise = torch.randn_like(sample)
        nonzero = (timestep > 0).float().view(-1, 1, 1, 1)
        return mean + nonzero * torch.sqrt(beta) * noise

    def ddim_step(
        self,
        noise_pred: torch.Tensor,
        timestep: torch.Tensor,
        prev_timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        alpha_t = self._extract(self.alpha_cumprod, timestep, sample.shape)
        alpha_prev = self._extract(self.alpha_cumprod, prev_timestep.clamp_min(0), sample.shape)
        pred_x0 = (sample - torch.sqrt(1.0 - alpha_t) * noise_pred) / torch.sqrt(alpha_t).clamp_min(1e-6)
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        prev_sample = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1.0 - alpha_prev) * noise_pred
        done = (prev_timestep < 0).float().view(-1, 1, 1, 1)
        return done * pred_x0 + (1.0 - done) * prev_sample
