"""Load the user-supplied GastroNet DINOv2 teacher backbone, strictly."""

import importlib
import math
import re
import sys
from pathlib import Path

import torch

from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.dependencies import prepend_import_path, verify_repository
from src.utils.files import file_hash


def teacher_backbone(checkpoint):
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("teacher"), dict
    ):
        raise ValueError(
            "Expected a GastroNet checkpoint containing a teacher state_dict"
        )
    backbone, head = {}, []
    for key, value in checkpoint["teacher"].items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise ValueError("Teacher must contain named tensors only")
        name = key.removeprefix("module.")
        if name.startswith("backbone."):
            clean = name.removeprefix("backbone.")
            if clean in backbone:
                raise ValueError("Duplicate backbone key after stripping prefix")
            backbone[clean] = value
        elif name.startswith("dino_head."):
            head.append({"key": name, "shape": list(value.shape)})
        else:
            raise ValueError(f"Unexpected teacher key: {name}")
    required = [
        "cls_token",
        "pos_embed",
        "register_tokens",
        "patch_embed.proj.weight",
        "blocks.0.mlp.fc1.weight",
    ]
    if any(key not in backbone for key in required):
        raise ValueError("Missing GastroNet ViT-B/14 architecture tensors")
    if (
        backbone["cls_token"].shape != (1, 1, 768)
        or backbone["patch_embed.proj.weight"].shape != (768, 3, 14, 14)
        or backbone["register_tokens"].shape != (1, 4, 768)
        or backbone["blocks.0.mlp.fc1.weight"].shape != (3072, 768)
    ):
        raise ValueError(
            "Checkpoint is not the supported GastroNet ViT-B/14 with four registers"
        )
    position = backbone["pos_embed"]
    if position.ndim != 3 or position.shape[0] != 1 or position.shape[2] != 768:
        raise ValueError("Invalid positional embeddings")
    side = math.isqrt(position.shape[1] - 1)
    if side * side != position.shape[1] - 1:
        raise ValueError("Checkpoint positional grid is not square")
    blocks = sorted(
        {
            int(m.group(1))
            for key in backbone
            if (m := re.match(r"blocks\.(\d+)\.", key))
        }
    )
    if blocks != list(range(12)):
        raise ValueError("Expected twelve contiguous transformer blocks")
    return backbone, {
        "architecture": "dinov2_vitb14_reg",
        "embedding_dim": 768,
        "patch_size": 14,
        "register_tokens": 4,
        "blocks": 12,
        "checkpoint_image_size": side * 14,
        "checkpoint_position_grid": [side, side],
        "backbone_keys": len(backbone),
        "excluded_pretraining_head": head,
    }


def load_gastronet_dinov2(
    weights, device="cpu", dtype="float32", repo=None, progress=None
):
    weights = Path(weights).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Local checkpoint missing: {weights}")
    dtypes = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype not in dtypes:
        raise ValueError("Unsupported model dtype")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    state, architecture = teacher_backbone(checkpoint)
    repo = Path(repo) if repo else PROJECT_ROOT / "third_party/dinov2"
    lock = load_settings(PROJECT_ROOT / "dinov2_source.lock.yaml")
    commit = verify_repository(repo, lock["commit"])
    prepend_import_path(repo)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = importlib.import_module("dinov2.hub.backbones")
        if not Path(module.__file__).resolve().is_relative_to(repo.resolve()):
            raise RuntimeError("Another dinov2 module is loaded; restart kernel")
        with torch.device("meta"):
            model = module.dinov2_vitb14_reg(
                pretrained=False, img_size=architecture["checkpoint_image_size"]
            )
        state = {
            key: value.to(device=device, dtype=dtypes[dtype])
            for key, value in state.items()
        }
        model.load_state_dict(state, strict=True, assign=True)
    finally:
        sys.dont_write_bytecode = previous
    del checkpoint, state
    model.eval().requires_grad_(False)
    if any(t.is_meta for t in model.parameters()) or any(
        t.is_meta for t in model.buffers()
    ):
        raise RuntimeError("Checkpoint did not materialize all tensors")
    if progress:
        progress(
            "All teacher backbone tensors loaded strictly; pretraining projector excluded."
        )
    checksum = file_hash(weights)
    return model, {
        **architecture,
        "name": "gastronet_dinov2_vitb14_reg",
        "source_commit": commit,
        "weights_path": str(weights),
        "weights_sha256": checksum,
        "device": str(device),
        "dtype": dtype,
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_source": "teacher.backbone",
        "loading": "meta+mmap+strict_assign",
        "interpolation": {
            "antialias": model.interpolate_antialias,
            "offset": model.interpolate_offset,
        },
        "pretraining_source": "GastroNet per user-provided provenance; checkpoint has no dataset manifest",
        "source_reference": "https://huggingface.co/BONS-AI-TUE-AMC/GastroNetDinov2",
    }
