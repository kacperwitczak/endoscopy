"""Read the common paired experiment and resolve its paths."""

from pathlib import Path

import torch
import yaml

from .data import control_degradation_options, degradation_options
from .paths import output_path

METHODS = ("gan", "fastcut", "unet", "dit")


def load_config(path, method, *, manifest=None, device=None, epochs=None):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        requested = yaml.safe_load(handle)
    if method not in METHODS:
        raise ValueError(f"Unknown restoration method {method!r}")
    model = requested["models"][method]
    training = {**requested["training"], **model.get("training", {})}
    sampling = {**requested["sampling"], **model.get("sampling", {})}
    data = {**requested["data"]}
    if any(type(data.get(key, False)) is not bool for key in ("horizontal_flip", "vertical_flip")):
        raise ValueError("Horizontal and vertical flip settings must be booleans")
    data["degradation"] = degradation_options(data.get("degradation", {}))
    if data.get("resize_mode", "letterbox") not in ("letterbox", "square_bicubic"):
        raise ValueError("Unknown RGB resize mode")
    if data.get("degradation_recipe", "paired") not in ("paired", "june_control"):
        raise ValueError("Unknown synthetic degradation recipe")
    control_degradation_options(data)
    data["manifest"] = str(
        Path(manifest).resolve() if manifest is not None else (path.parent / data["manifest"]).resolve()
    )
    if data.get("telea_cache"):
        data["telea_cache"] = str(output_path(path.parent / data["telea_cache"]))
    if epochs is not None:
        training["epochs"] = epochs
    capsule_count = training.get("capsule_sample_count", training["sample_count"])
    capsule_class_count = training.get("capsule_frames_per_class")
    if (
        data["image_size"] < 32 or data["image_size"] % 8
        or data["validation_images"] < 0
        or training["epochs"] < 1 or training["batch_size"] < 1
        or type(training.get("drop_last", False)) is not bool
        or training["workers"] < 0 or training["sample_count"] < 0
        or type(capsule_count) is not int or capsule_count < 0
        or (capsule_class_count is not None and (type(capsule_class_count) is not int or capsule_class_count < 1))
        or training["lr"] <= 0 or training["grad_clip"] <= 0
        or sampling["steps"] < 1
        or training["precision"] not in ("float32", "bf16", "fp16")
    ):
        raise ValueError("Invalid geometry, training budget or precision in SRC4 configuration")
    if method == "dit" and data["image_size"] != 256:
        raise ValueError("The GastroNet/RAE DiT requires image_size: 256")
    if training["precision"] == "fp16" and method != "unet":
        raise ValueError("FP16 gradient scaling is supported by the U-Net training loop")
    if "capsule_preview_strengths" in sampling:
        strengths = sampling["capsule_preview_strengths"]
        if (
            method != "unet" or not isinstance(strengths, list) or not strengths
            or any(type(value) not in (int, float) or not 0 < value <= 1 for value in strengths)
            or len(set(strengths)) != len(strengths)
        ):
            raise ValueError("U-Net capsule preview strengths must be distinct values in (0, 1]")
    selected = device or requested["device"]
    if selected == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    resolved_device = torch.device(selected)
    if resolved_device.type == "cuda" and resolved_device.index is None:
        resolved_device = torch.device("cuda", torch.cuda.current_device())
    if resolved_device.type not in ("cpu", "cuda"):
        raise ValueError("SRC4 supports cpu and cuda devices")
    return {
        "method": method,
        "device": str(resolved_device),
        "seed": requested["seed"],
        "data": data,
        "model": model.get("options", {}),
        "sampling": sampling,
        "training": training,
        "output": str(output_path(path.parent / requested["output"])),
    }


def build_model(config, device):
    if config["method"] == "dit":
        from .models.dit import build_dit_model

        return build_dit_model(config["model"], device)
    from .models.pixel import build_pixel_model

    return build_pixel_model(config["method"], config["model"]).to(device)
