"""Frozen official SSL4GIE ResNet-50/DeepLabV3+ polyp evaluator."""

import importlib.metadata
import sys

import numpy as np
import torch
from PIL import Image

from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.files import file_hash
from src.utils.modes import evaluating


def segmentation_runtime(lock):
    runtime = (PROJECT_ROOT / lock["runtime"]["directory"]).resolve()
    installed = {
        d.metadata["Name"].lower().replace("_", "-"): d.version
        for d in importlib.metadata.distributions(path=[str(runtime)])
    }
    for name, version in lock["runtime"]["packages"].items():
        if installed.get(name) != version:
            raise ValueError(
                "Segmentation runtime missing; run python scripts/setup.py --component segmentation"
            )
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    return runtime


def load_polyp_segmenter(lock_path, device="cpu"):
    lock = load_settings(lock_path)
    segmentation_runtime(lock)
    spec = lock["model"]
    path = PROJECT_ROOT / spec["checkpoint"]
    if path.stat().st_size != spec["bytes"] or file_hash(path) != spec["sha256"]:
        raise ValueError("Segmentation checkpoint differs from pinned authors weights")
    import segmentation_models_pytorch as smp

    if smp.__version__ != lock["runtime"]["packages"]["segmentation-models-pytorch"]:
        raise ValueError(
            "Another SMP version is already imported; start a fresh process"
        )
    # Authors' checkpoint also contains optimizer/RNG and numpy metric scalars.
    # Allow only numpy array/scalar reconstruction, retain weights_only=True.
    from numpy.core import multiarray

    allowed = [
        (multiarray.scalar, "numpy.core.multiarray.scalar"),
        (multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.dtype,
        np.ndarray,
        *[
            type(np.dtype(d))
            for d in ("float64", "float32", "int64", "int32", "uint32")
        ],
    ]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, {
        **spec,
        "source_commit": lock["source"]["commit"],
        "runtime": lock["runtime"],
        "authors_checkpoint_epoch": checkpoint["epoch"],
        "frozen": True,
        "protocol": "RGB PIL bicubic resize 224; ImageNet normalization; resize logits bilinear antialias; sigmoid; fixed threshold",
    }


def segment_image(model, image, device="cpu", threshold=0.5):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between zero and one")
    # Same PIL resize and normalization as SSL4GIE Binary_segmentation/Data.
    from torchvision.transforms import functional as TF

    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    tensor = TF.normalize(
        TF.to_tensor(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    )
    with evaluating(model), torch.inference_mode():
        logits = model(tensor.unsqueeze(0).to(device)).float()
        if logits.shape != (1, 1, 224, 224) or not torch.isfinite(logits).all():
            raise ValueError("Segmenter must return finite binary logits [1,1,224,224]")
        probability = TF.resize(
            logits, [image.height, image.width], antialias=True
        ).sigmoid()[0, 0]
    probability = probability.cpu().numpy()
    return probability, probability > threshold
