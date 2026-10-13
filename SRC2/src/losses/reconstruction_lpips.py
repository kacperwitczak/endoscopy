"""Frozen LPIPS with explicit local weights; never downloads at training time."""

import hashlib
import importlib.metadata
import zipfile
from pathlib import Path

import torch

from src.utils.config import PROJECT_ROOT


def perceptual_provenance(spec):
    required = {
        "net",
        "version",
        "backbone",
        "backbone_sha256",
        "calibration",
        "calibration_sha256",
    }
    if (
        set(spec) != required
        or spec["net"] not in ("alex", "vgg")
        or spec["version"] != "0.1"
    ):
        raise ValueError(
            "Local reconstruction LPIPS requires alex/vgg, version 0.1 and pinned assets"
        )
    result = {
        "net": spec["net"],
        "version": "0.1",
        "lpips_package": importlib.metadata.version("lpips"),
        "torchvision_package": importlib.metadata.version("torchvision"),
        "protocol": "frozen eval network; RGB [-1,1]; raw training output, clipped reporting output",
    }
    for key in ("backbone", "calibration"):
        path = PROJECT_ROOT / spec[key]
        with Path(path).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != spec[f"{key}_sha256"]:
            raise ValueError(f"LPIPS {key} differs from the pinned configuration")
        result[f"{key}_sha256"] = checksum
    return result


def load_reconstruction_lpips(spec, device):
    provenance = perceptual_provenance(spec)
    import lpips

    # Build without pretrained downloads, then load EVERY used feature/calibration
    # parameter explicitly. Constructor randomness must not alter training RNG.
    with torch.random.fork_rng(devices=[]):
        model = lpips.LPIPS(
            net=spec["net"],
            version="0.1",
            pnet_rand=True,
            pretrained=False,
            eval_mode=True,
            verbose=False,
        )
    backbone_path = PROJECT_ROOT / spec["backbone"]
    # Official VGG16 uses the legacy checkpoint format, which cannot be mmap'ed.
    backbone = torch.load(
        backbone_path,
        map_location="cpu",
        weights_only=True,
        mmap=zipfile.is_zipfile(backbone_path),
    )
    for layer in model.net.children():
        layer.load_state_dict(
            {key: backbone[f"features.{key}"] for key in layer.state_dict()},
            strict=True,
        )
    calibration = torch.load(
        PROJECT_ROOT / spec["calibration"], map_location="cpu", weights_only=True
    )
    expected = {
        key
        for key in model.state_dict()
        if key.startswith(tuple(f"lin{i}." for i in range(5)))
    }
    if set(calibration) != expected:
        raise ValueError("LPIPS calibration keys differ from the author implementation")
    loaded = model.load_state_dict(calibration, strict=False)
    if loaded.unexpected_keys:
        raise ValueError("Unexpected LPIPS calibration weights")
    model.pnet_rand = False
    return model.eval().requires_grad_(False).to(device), provenance
