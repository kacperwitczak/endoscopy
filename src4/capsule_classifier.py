"""Classifier options for the Kvasir-Capsule to AIIMS benchmark."""

import importlib
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from benchamarks.shared.models import build_model as build_shared_model
from benchamarks.shared.models import model_spec as shared_model_spec


class GastroNetClassifier(nn.Module):
    def __init__(self, encoder, metadata, num_classes):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.metadata = metadata
        self.head = nn.Linear(metadata["embedding_dim"], num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def embed(self, images):
        return self.encoder(images).float()

    def forward(self, images):
        return self.head(self.embed(images))


def load_gastronet(weights):
    src2 = Path(__file__).resolve().parents[1] / "SRC2"
    src = importlib.import_module("src")
    original_path = src.__path__
    try:
        src.__path__ = [*original_path, str(src2 / "src")]
        loader = importlib.import_module("src.models.encoders.gastronet")
        if not Path(loader.__file__).resolve().is_relative_to(src2 / "src"):
            raise RuntimeError("The loaded GastroNet encoder is outside SRC2")
        return loader.load_gastronet_dinov2(weights, repo=src2 / "third_party/dinov2")
    finally:
        src.__path__ = original_path


def checkpoint_module(model):
    return model.head if isinstance(model, GastroNetClassifier) else model


def model_spec(config):
    spec = config.get("model", {})
    if isinstance(spec, dict) and spec.get("architecture") == "gastronet":
        weights = spec.get("weights")
        if set(spec) - {"architecture", "weights"} or not isinstance(weights, str) or not weights:
            raise ValueError("GastroNet requires model.weights pointing to a local checkpoint")
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"GastroNet checkpoint missing: {weights}")
        return {"architecture": "gastronet", "weights": str(weights)}
    if not isinstance(spec, dict) or spec.get("architecture") != "efficientnet_b0":
        return shared_model_spec(config)
    if set(spec) - {"architecture", "weights"} or spec.get("weights") not in (None, "IMAGENET1K_V1"):
        raise ValueError("EfficientNet-B0 accepts model.weights IMAGENET1K_V1 or null")
    return {"architecture": "efficientnet_b0", "weights": spec.get("weights")}


def build_model(spec, num_classes, *, initialize=True):
    if spec["architecture"] == "gastronet":
        encoder, metadata = load_gastronet(spec["weights"])
        return GastroNetClassifier(encoder, metadata, num_classes)
    if spec["architecture"] != "efficientnet_b0":
        return build_shared_model(spec, num_classes, initialize=initialize)
    if not initialize or spec["weights"] is None:
        return models.efficientnet_b0(weights=None, num_classes=num_classes)
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights[spec["weights"]])
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
