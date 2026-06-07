from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GANLoss(nn.Module):
    def __init__(self, mode: str = "lsgan") -> None:
        super().__init__()
        if mode not in {"lsgan", "bce"}:
            raise ValueError("mode must be 'lsgan' or 'bce'")
        self.mode = mode

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        if self.mode == "lsgan":
            return F.mse_loss(prediction, target)
        return F.binary_cross_entropy_with_logits(prediction, target)


def rgb_to_gray(image: torch.Tensor) -> torch.Tensor:
    unit = (image + 1.0) * 0.5 if image.min() < 0 else image
    return 0.299 * unit[:, 0:1] + 0.587 * unit[:, 1:2] + 0.114 * unit[:, 2:3]


def gradient_edges(image: torch.Tensor, mode: str = "sobel") -> torch.Tensor:
    gray = rgb_to_gray(image)
    if mode == "blurred_sobel":
        gray = F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device)
    elif mode == "sobel":
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device)
    elif mode == "scharr":
        kernel_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=gray.dtype, device=gray.device)
    else:
        raise ValueError(f"Unsupported edge mode: {mode}")
    kernel_y = kernel_x.t()
    gx = F.conv2d(gray, kernel_x.view(1, 1, 3, 3), padding=1)
    gy = F.conv2d(gray, kernel_y.view(1, 1, 3, 3), padding=1)
    edge = torch.sqrt(gx.square() + gy.square() + 1e-8)
    return edge / edge.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)


def sobel_edges(image: torch.Tensor) -> torch.Tensor:
    return gradient_edges(image, mode="sobel")


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return F.l1_loss(a, b)
    if mask.shape[-2:] != a.shape[-2:]:
        mask = F.interpolate(mask, size=a.shape[-2:], mode="bilinear", align_corners=False)
    while mask.ndim < a.ndim:
        mask = mask.unsqueeze(1)
    loss = (a - b).abs() * mask
    return loss.sum() / mask.sum().clamp_min(1.0)


class EdgeConsistencyLoss(nn.Module):
    def __init__(self, mode: str = "blurred_sobel") -> None:
        super().__init__()
        if mode not in {"sobel", "blurred_sobel", "scharr", "multiscale_sobel"}:
            raise ValueError("mode must be one of: sobel, blurred_sobel, scharr, multiscale_sobel")
        self.mode = mode

    def forward(self, source: torch.Tensor, translated: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode != "multiscale_sobel":
            return masked_l1(gradient_edges(source, self.mode), gradient_edges(translated, self.mode), mask)

        loss = torch.zeros((), device=source.device, dtype=source.dtype)
        for scale in (1.0, 0.5, 0.25):
            if scale == 1.0:
                src = source
                fake = translated
                scaled_mask = mask
            else:
                src = F.interpolate(source, scale_factor=scale, mode="bilinear", align_corners=False)
                fake = F.interpolate(translated, scale_factor=scale, mode="bilinear", align_corners=False)
                scaled_mask = (
                    F.interpolate(mask, size=src.shape[-2:], mode="bilinear", align_corners=False)
                    if mask is not None
                    else None
                )
            loss = loss + masked_l1(
                gradient_edges(src, "blurred_sobel"),
                gradient_edges(fake, "blurred_sobel"),
                scaled_mask,
            )
        return loss / 3.0


def _rgb_to_unit(image: torch.Tensor) -> torch.Tensor:
    return (image + 1.0) * 0.5 if image.min() < 0 else image


def _rgb_to_yuv(image: torch.Tensor) -> torch.Tensor:
    rgb = _rgb_to_unit(image)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return torch.cat([y, u, v], dim=1)


class LowFrequencyColorLoss(nn.Module):
    """Preserve coarse chroma layout while allowing local texture/style changes."""

    def __init__(self, pool_size: int = 16) -> None:
        super().__init__()
        self.pool_size = pool_size

    def forward(self, source: torch.Tensor, translated: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        src = _rgb_to_yuv(source)[:, 1:3]
        fake = _rgb_to_yuv(translated)[:, 1:3]
        src = F.adaptive_avg_pool2d(src, self.pool_size)
        fake = F.adaptive_avg_pool2d(fake, self.pool_size)
        pooled_mask = None
        if mask is not None:
            pooled_mask = F.adaptive_avg_pool2d(mask, self.pool_size)
        return masked_l1(src, fake, pooled_mask)


class TargetColorStatsLoss(nn.Module):
    """Match generated batch color moments to target-domain batch color moments."""

    def forward(self, translated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        fake = _rgb_to_unit(translated)
        real = _rgb_to_unit(target)
        reduce_dims = (0, 2, 3)
        fake_mean = fake.mean(dim=reduce_dims)
        real_mean = real.mean(dim=reduce_dims)
        fake_std = fake.std(dim=reduce_dims)
        real_std = real.std(dim=reduce_dims)
        return F.l1_loss(fake_mean, real_mean) + F.l1_loss(fake_std, real_std)


class TotalVariationLoss(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        dx = (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean()
        dy = (image[:, :, 1:, :] - image[:, :, :-1, :]).abs().mean()
        return dx + dy


class DinoFeatureLoss(nn.Module):
    """Frozen DINOv2 content loss. Expensive, but useful for structure preservation."""

    def __init__(self, model_id: str = "facebook/dinov2-small") -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        mean = torch.tensor(self.processor.image_mean).view(1, 3, 1, 1)
        std = torch.tensor(self.processor.image_std).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        image = (image + 1.0) * 0.5
        image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
        return (image - self.mean.to(image.device)) / self.std.to(image.device)

    def forward(self, source: torch.Tensor, translated: torch.Tensor) -> torch.Tensor:
        src = self._prepare(source)
        fake = self._prepare(translated)
        src_features = self.model(src).last_hidden_state[:, 0]
        fake_features = self.model(fake).last_hidden_state[:, 0]
        src_features = F.normalize(src_features, dim=1)
        fake_features = F.normalize(fake_features, dim=1)
        return 1.0 - (src_features * fake_features).sum(dim=1).mean()
