"""Translation methods operate on one BCHW RGB image in [0, 1] at native resolution."""

import hashlib
import importlib
import json
from pathlib import Path

import torch

from .tasks import read_image, resize


def translator_provenance(spec, direction, rows, base):
    """Check declared fitted groups against the benchmark's translator allocation."""
    if spec["kind"] in ("identity", "resize", "lab"):
        return {"method": spec["kind"], "reference_split": "translator_train" if spec["kind"] == "lab" else None}
    path = spec.get("fit_groups", {}).get(direction)
    if path is None:
        return {"method": spec["kind"], "provenance": "unverified_external"}
    raw = (base / path).read_bytes()
    used = json.loads(raw)
    allowed = {"translator_train", "translator_posttrain", "translator_val"}
    if not isinstance(used, dict) or not used or not set(used) <= allowed:
        raise ValueError("fit_groups must map translator split names to group ID lists")
    by_role = {s: {r["group_id"] for r in rows if r["split"] == s} for s in allowed}
    for role, groups in used.items():
        if not isinstance(groups, list) or not groups or set(groups) - by_role[role]:
            raise ValueError(f"Translator provenance conflicts with {role}")
    return {"method": spec["kind"], "provenance": "declared_groups_checked",
            "fit_groups_sha256": hashlib.sha256(raw).hexdigest(), "splits": sorted(used)}


def _lab_statistics(image):
    from kornia.color import rgb_to_lab

    lab = rgb_to_lab(image)
    return lab, lab.mean((-2, -1), keepdim=True), lab.std((-2, -1), correction=0, keepdim=True)


def _color_transfer(reference, device):
    from kornia.color import lab_to_rgb

    if not reference:
        raise ValueError("lab needs reference-domain images in translator_train")
    mean = torch.zeros(1, 3, 1, 1, device=device)
    second_moment = torch.zeros_like(mean)
    for row in reference:
        _, mu, sigma = _lab_statistics(read_image(row).to(device))
        mean += mu
        second_moment += sigma.square() + mu.square()
    mean /= len(reference)
    std = (second_moment / len(reference) - mean.square()).clamp_min(0).sqrt()

    def translate(image):
        lab, mu, sigma = _lab_statistics(image)
        return lab_to_rgb((lab - mu) / sigma.clamp_min(1e-5) * std + mean)

    return translate


def _cut(checkpoint, device):
    from endo_cut_translate.config import ExperimentConfig
    from endo_cut_translate.evaluate import load_generator
    from endo_translate.data import build_condition

    cfg = ExperimentConfig()
    model = load_generator(Path(checkpoint), cfg, device)
    size = cfg.data.image_size

    def translate(image):
        reduced = resize(image, (size, size)) * 2 - 1
        condition = build_condition(reduced[0], cfg.data).unsqueeze(0)
        result = ((model(condition) + 1) / 2).clamp(0, 1)
        return resize(result, image.shape[-2:])

    return translate


def build_translator(spec, source, destination, rows, device, config_dir):
    kind = spec["kind"]
    direction = f"{source}_to_{destination}"
    reference = sorted((r for r in rows if r["split"] == "translator_train"
                        and r["domain"] == destination), key=lambda r: r["sample_id"])
    if kind == "identity":
        translate = lambda image: image
    elif kind == "resize":
        size = int(spec.get("size", 256))
        translate = lambda image: resize(resize(image, (size, size)), image.shape[-2:])
    elif kind == "lab":
        translate = _color_transfer(reference, device)
    elif kind in ("cut", "fastcut"):
        if direction not in spec["checkpoints"]:
            raise ValueError(f"Missing {direction} translator checkpoint")
        translate = _cut(config_dir / spec["checkpoints"][direction], device)
    elif kind == "plugin":
        module, name = spec["factory"].split(":")
        factory = getattr(importlib.import_module(module), name)
        translate = factory(source=source, destination=destination, reference=reference,
                            device=device, config_dir=config_dir, options=spec.get("options", {}))
    else:
        raise ValueError(f"Unknown translator {kind}")

    @torch.no_grad()
    def checked(image):
        result = translate(image)
        if result.shape != image.shape or result.device != image.device or not result.is_floating_point():
            raise ValueError(f"{kind} must preserve RGB shape and device")
        if not torch.isfinite(result).all() or result.min() < -1e-5 or result.max() > 1.00001:
            raise ValueError(f"{kind} returned invalid RGB values")
        return result.clamp(0, 1)

    return checked
