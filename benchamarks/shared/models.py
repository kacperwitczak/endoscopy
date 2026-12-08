"""Classifier architectures and explicit initialization shared by both benchmarks."""

CLASSIFICATION_ARCHITECTURES = ("resnet50",)


def model_spec(config):
    task = config["task"]
    classification = task in ("anatomy", "polyp")
    default = "resnet50" if classification else "fcn_resnet50"
    spec = config.get("model", {})
    if not isinstance(spec, dict) or set(spec) - {"architecture", "weights"}:
        raise ValueError("model must contain only architecture and weights")
    architecture = spec.get("architecture", default)
    allowed = CLASSIFICATION_ARCHITECTURES if classification else ("fcn_resnet50",)
    if architecture not in allowed:
        raise ValueError(f"Unsupported {task} architecture {architecture!r}; choose from {allowed}")
    weights = spec.get("weights")
    allowed_weights = (None, "IMAGENET1K_V2") if architecture == "resnet50" else (None,)
    if weights not in allowed_weights:
        raise ValueError(f"Unsupported weights {weights!r} for {architecture}; choose from {allowed_weights}")
    return {"architecture": architecture, "weights": weights}


def build_model(spec, num_classes, *, initialize=True):
    from torch import nn
    from torchvision import models

    architecture = spec["architecture"]
    if architecture == "fcn_resnet50":
        return models.segmentation.fcn_resnet50(weights=None, weights_backbone=None, num_classes=1)
    if architecture == "resnet50":
        weights = models.ResNet50_Weights[spec["weights"]] if initialize and spec["weights"] else None
        if weights is None:
            return models.resnet50(weights=None, num_classes=num_classes)
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")
