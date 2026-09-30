"""PatchNCE dla CUT i FastCUT."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def sample_patches(
    feature: torch.Tensor,
    count: int,
    ids: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losuje i normalizuje cechy; maska wyklucza obszary niepewne."""

    batch, channels, height, width = feature.shape
    flattened = feature.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
    if ids is None:
        if valid_mask is not None:
            if valid_mask.ndim == 3:
                valid_mask = valid_mask.unsqueeze(1)
            resized = F.adaptive_avg_pool2d(valid_mask.float(), (height, width))
            invalid = (resized < 0.999).float()
            invalid = F.max_pool2d(invalid, kernel_size=3, stride=1, padding=1)
            allowed = torch.nonzero((invalid == 0).reshape(-1), as_tuple=False).flatten()
        else:
            allowed = torch.arange(flattened.shape[0], device=feature.device)
        if allowed.numel() == 0:
            ids = torch.empty(0, dtype=torch.long, device=feature.device)
        else:
            order = torch.randperm(allowed.numel(), device=feature.device)[: min(count, allowed.numel())]
            ids = allowed[order]
    return F.normalize(flattened[ids], dim=1), ids


class PatchNCELoss(nn.Module):
    """Kontrastowa strata lokalnych cech source i translated."""

    def __init__(self, temperature: float = 0.07, num_patches: int = 256) -> None:
        super().__init__()
        self.temperature = temperature
        self.num_patches = num_patches

    def forward(
        self,
        query_features: list[torch.Tensor],
        key_features: list[torch.Tensor],
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Maksymalizuje zgodność patcha query z odpowiadającym mu key."""

        losses = []
        for query, key in zip(query_features, key_features, strict=True):
            key_sample, ids = sample_patches(key.detach(), self.num_patches, valid_mask=valid_mask)
            if ids.numel() == 0:
                losses.append(query.sum() * 0.0)
                continue
            query_sample, _ = sample_patches(query, self.num_patches, ids)
            logits = query_sample @ key_sample.t() / self.temperature
            labels = torch.arange(logits.shape[0], device=logits.device)
            losses.append(F.cross_entropy(logits, labels))
        return torch.stack(losses).mean()
