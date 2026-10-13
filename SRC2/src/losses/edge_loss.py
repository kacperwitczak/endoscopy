import torch
from torch import nn
from torch.nn import functional as F

from src.utils.validation import matching_rgb


class Sobel(nn.Module):
    """Luminance gradients after [-1,1] → [0,1], replicated boundary, /8 scale."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "weights", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        )
        kernel = (
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
        )
        self.register_buffer("kernel", torch.stack((kernel, kernel.T)).unsqueeze(1))

    def forward(self, image):
        gray = (((image + 1) / 2) * self.weights).sum(dim=1, keepdim=True)
        return F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), self.kernel)


class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel = Sobel()

    def forward(self, source, translated):
        matching_rgb(source, translated)
        return F.l1_loss(self.sobel(source).detach(), self.sobel(translated))
