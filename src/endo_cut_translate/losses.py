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


def sample_patches(
    feat: torch.Tensor,
    num_patches: int,
    patch_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, channels, height, width = feat.shape
    feat = feat.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
    total = feat.shape[0]
    if patch_ids is None:
        count = min(num_patches, total)
        patch_ids = torch.randperm(total, device=feat.device)[:count]
    feat = F.normalize(feat[patch_ids], dim=1)
    return feat, patch_ids


class PatchNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.07, num_patches: int = 256) -> None:
        super().__init__()
        self.temperature = temperature
        self.num_patches = num_patches

    def forward(self, query_feats: list[torch.Tensor], key_feats: list[torch.Tensor]) -> torch.Tensor:
        losses = []
        for query, key in zip(query_feats, key_feats):
            key_sample, patch_ids = sample_patches(key.detach(), self.num_patches)
            query_sample, _ = sample_patches(query, self.num_patches, patch_ids)
            logits = query_sample @ key_sample.t() / self.temperature
            labels = torch.arange(logits.shape[0], device=logits.device)
            losses.append(F.cross_entropy(logits, labels))
        return torch.stack(losses).mean()
