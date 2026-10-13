"""Reconstruction objectives, separate from reporting metrics."""

from torch import nn
from torch.nn import functional as F

from src.losses.edge_loss import EdgeLoss
from src.utils.validation import finite_number, matching_rgb


def validate_reconstruction_weights(weights):
    required = {"lambda_l1", "lambda_ssim", "lambda_edge"}
    if not required.issubset(weights) or set(weights) - required - {"lambda_lpips"}:
        raise ValueError(
            "Specify lambda_l1, lambda_ssim, lambda_edge and optional lambda_lpips"
        )
    for name, value in weights.items():
        finite_number(value, name, minimum=0)
    if not any(weights.values()):
        raise ValueError("Reconstruction weights must not all be zero")


class ReconstructionLoss(nn.Module):
    """L1 on RGB [0,1], local box-window SSIM, and existing luminance Sobel loss.

    Training SSIM uses 11x11 windows and population moments. Reporting uses
    the existing independent skimage SSIM protocol, so the two are not identical.
    """

    def __init__(self, weights, perceptual=None):
        super().__init__()
        validate_reconstruction_weights(weights)
        self.weights = weights
        self.edge = EdgeLoss()
        if weights.get("lambda_lpips", 0) and perceptual is None:
            raise ValueError("Positive lambda_lpips requires a frozen perceptual model")
        self.perceptual = (
            perceptual.eval().requires_grad_(False) if perceptual is not None else None
        )

    def train(self, mode=True):
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self

    def forward(self, source, reconstructed):
        matching_rgb(source, reconstructed, minimum_size=11)
        a, b = (source + 1) / 2, (reconstructed + 1) / 2

        terms = {}
        if self.weights["lambda_l1"]:
            terms["l1"] = F.l1_loss(a, b)
        if self.weights["lambda_ssim"]:
            terms["ssim_loss"] = 1 - box_ssim(a, b)
        if self.weights["lambda_edge"]:
            terms["edge"] = self.edge(source, reconstructed)
        total = sum(
            self.weights[key] * terms[term]
            for key, term in (
                ("lambda_l1", "l1"),
                ("lambda_ssim", "ssim_loss"),
                ("lambda_edge", "edge"),
            )
            if self.weights[key]
        )
        if self.weights.get("lambda_lpips", 0):
            # Keep raw reconstruction gradients, as in official RAE stage 1.
            terms["lpips"] = self.perceptual(source.detach(), reconstructed).mean()
            total = total + self.weights["lambda_lpips"] * terms["lpips"]
        return total, terms


def box_ssim(a, b):
    """Differentiable 11px population-moment SSIM for the optional training loss."""

    def pool(x):
        return F.avg_pool2d(x, 11, stride=1)

    ma, mb = pool(a), pool(b)
    va = (pool(a * a) - ma * ma).clamp_min(0)
    vb = (pool(b * b) - mb * mb).clamp_min(0)
    covariance = pool(a * b) - ma * mb
    return (
        (2 * ma * mb + 0.01**2)
        * (2 * covariance + 0.03**2)
        / ((ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2))
    ).mean()
