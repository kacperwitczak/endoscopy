import torch
from torch import nn
from torch.nn import functional as F

from src.utils.validation import matching_rgb


class FrozenFeatureLoss(nn.Module):
    """Encoder contract: RGB float [0,1] BCHW → tensor or list/tuple of tensors.

    Required resize/normalization/layer selection must be inside the supplied
    TorchScript encoder, and documented in its provenance.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, source, translated):
        matching_rgb(source, translated)
        with torch.no_grad():
            real = self.encoder((source + 1) / 2)
        fake = self.encoder((translated + 1) / 2)
        real = [real] if isinstance(real, torch.Tensor) else real
        fake = [fake] if isinstance(fake, torch.Tensor) else fake
        if len(real) != len(fake) or not real:
            raise ValueError("Invalid encoder outputs")
        if any(
            not isinstance(a, torch.Tensor)
            or not isinstance(b, torch.Tensor)
            or a.shape != b.shape
            for a, b in zip(real, fake)
        ):
            raise ValueError(
                "Feature tensors must have identical shapes; broadcasting is forbidden"
            )
        return torch.stack([F.l1_loss(a, b) for a, b in zip(real, fake)]).mean()
