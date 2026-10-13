"""Exportable ResNet feature wrapper; weights are supplied explicitly, never random."""

import torch
from torch import nn
from torch.nn import functional as F


class ResNetFeatures(nn.Module):
    def __init__(self, network, layers=(1, 2, 3), embedding=False, size=224):
        super().__init__()
        from src.utils.validation import integer

        integer(size, "feature size")
        if (
            not layers
            or list(layers) != sorted(set(layers))
            or any(layer not in (1, 2, 3, 4) for layer in layers)
        ):
            raise ValueError(
                "ResNet feature layers must be distinct increasing indices 1..4"
            )
        self.network = network
        self.layers = list(layers)
        self.embedding = embedding
        self.size = size
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, image):
        x = (
            F.interpolate(
                image, size=(self.size, self.size), mode="bilinear", align_corners=False
            )
            - self.mean
        ) / self.std
        n = self.network
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        features = []
        x = n.layer1(x)
        if 1 in self.layers:
            features.append(x)
        x = n.layer2(x)
        if 2 in self.layers:
            features.append(x)
        x = n.layer3(x)
        if 3 in self.layers:
            features.append(x)
        x = n.layer4(x)
        if 4 in self.layers:
            features.append(x)
        if self.embedding:
            return torch.cat(
                [F.adaptive_avg_pool2d(f, 1).flatten(1) for f in features], dim=1
            )
        return tuple(features)
