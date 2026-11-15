from __future__ import annotations

import importlib
import os
import shutil
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported checkpoint format in {path}.")
    return {str(key).removeprefix("module."): value for key, value in checkpoint.items() if isinstance(value, torch.Tensor)}


class PolypPVT:
    """Adapter for the official Polyp-PVT implementation and trained checkpoint."""

    input_size = 352
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    def __init__(self, checkpoint: Path, implementation_root: Path, device: torch.device) -> None:
        self.checkpoint = Path(checkpoint)
        self.implementation_root = Path(implementation_root)
        self.device = device
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Polyp-PVT checkpoint was not found: {self.checkpoint}")
        if not (self.implementation_root / "lib" / "pvt.py").is_file():
            raise FileNotFoundError(
                "Polyp-PVT implementation was not found. Clone the official repository into "
                f"{self.implementation_root}, or set implementation_root for the expert in YAML."
            )
        self.model = self._load_model().to(device).eval()

    def _load_model(self) -> torch.nn.Module:
        state_dict = _load_state_dict(self.checkpoint)
        backbone_state = {
            key.removeprefix("backbone."): value
            for key, value in state_dict.items()
            if key.startswith("backbone.")
        }
        if not backbone_state:
            raise ValueError("The Polyp-PVT checkpoint does not contain backbone weights.")

        source_root = str(self.implementation_root.resolve())
        temporary_root = Path(__file__).resolve().parent / "outputs" / ("pvt_init_" + uuid4().hex)
        temporary_root.mkdir(parents=True)
        sys.path.insert(0, source_root)
        try:
            backbone_path = temporary_root / "pretrained_pth" / "pvt_v2_b2.pth"
            backbone_path.parent.mkdir()
            torch.save(backbone_state, backbone_path)
            with _working_directory(temporary_root):
                module = importlib.import_module("lib.pvt")
                if Path(module.__file__).resolve() != Path(source_root) / "lib" / "pvt.py":
                    raise ValueError("A different Polyp-PVT implementation has already been imported")
                model = module.PolypPVT()
            model.load_state_dict(state_dict, strict=True)
        finally:
            sys.path.remove(source_root)
            shutil.rmtree(temporary_root)
        return model

    @torch.inference_mode()
    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """Return a probability mask at the original spatial resolution."""
        original_size = image.shape[-2:]
        resized = F.interpolate(image, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.imagenet_mean, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.imagenet_std, device=self.device).view(1, 3, 1, 1)
        normalized = (resized.to(self.device) - mean) / std
        first, second = self.model(normalized)
        probabilities = torch.sigmoid(first + second)
        return F.interpolate(probabilities, size=original_size, mode="bilinear", align_corners=False)
