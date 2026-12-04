"""Shared geometry, group splits and reproducible synthetic endoscopy pairs."""

import hashlib
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset, Sampler
from torchvision.transforms.functional import to_pil_image

from benchamarks.shared.manifest import (
    assign_splits,
    audit_files,
    read_manifest,
    split_summary,
    write_manifest,
)
from benchamarks.shared.tasks import read_image
from endo_pipeline.src.endo_pipeline.config import DegradationConfig
from endo_pipeline.src.endo_pipeline.data.degradation import SyntheticCapsuleDegradation
from src.endo_translate.data import _resize_square, _to_normalized_tensor

from .degradation import ControlDegradationConfig, downsample_twice
from .paths import REPO, output_path

TRAIN_ROLE = "translator_train"
VALIDATION_ROLE = "translator_val"


def seed_for(seed, key):
    data = f"{seed}:{key}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def normalize_image(image, size, *, resize_mode="letterbox"):
    """Normalize RGB [0,1] and return the field occupied by the input image."""
    if resize_mode == "square_bicubic":
        pixels = image.mul(255).round().to(torch.uint8).cpu()
        resized = torch.stack([_to_normalized_tensor(_resize_square(to_pil_image(frame), size)) for frame in pixels])
        return resized.to(image.device), (0, 0, size, size)
    height, width = image.shape[-2:]
    scale = size / max(height, width)
    fitted = (max(1, round(height * scale)), max(1, round(width * scale)))
    image = F.interpolate(image, size=fitted, mode="bilinear", align_corners=False, antialias=True)
    top = (size - fitted[0]) // 2
    left = (size - fitted[1]) // 2
    image = F.pad(
        image, (left, size - fitted[1] - left, top, size - fitted[0] - top)
    )
    return image.mul(2).sub(1), (top, left, *fitted)


def decode_image(image, field, size):
    top, left, height, width = field
    image = image[:, :, top : top + height, left : left + width]
    image = image.clamp(-1, 1).add(1).mul(0.5)
    return F.interpolate(
        image, size=size, mode="bilinear", align_corners=False, antialias=True
    ).clamp(0, 1)


def degradation_options(overrides):
    defaults_path = REPO / "endo_pipeline/configs/degradation_defaults.yaml"
    with defaults_path.open(encoding="utf-8") as handle:
        probabilities = yaml.safe_load(handle)["data"]["target"]["degradation"]["probabilities"]
    options = {"enabled": True, "mode": "paired", "capsule_fov": True, **overrides}
    options["probabilities"] = {**probabilities, **options.get("probabilities", {})}
    config = DegradationConfig(**options)
    if (
        not config.enabled
        or config.mode != "paired"
        or not 0 < config.probability <= 1
        or not 0 <= config.min_strength <= config.max_strength <= 1
        or set(config.probabilities) != set(probabilities)
        or any(not 0 <= p <= 1 for p in config.probabilities.values())
    ):
        raise ValueError("Invalid paired legacy degradation settings")
    return options


def control_degradation_options(data):
    is_june_recipe = data.get("degradation_recipe") == "june_control"
    always_downsample = data.get("always_downsample", False)
    if type(always_downsample) is not bool or (always_downsample and not is_june_recipe):
        raise ValueError("data.always_downsample must be a boolean for the June recipe")
    if not is_june_recipe:
        return None
    options = data["degradation"]
    probabilities = options["probabilities"]
    if options["probability"] != 1 or not all(options[key] for key in probabilities):
        raise ValueError("Set the June recipe probability to 1 and use per-operation probabilities")
    return ControlDegradationConfig(
        enabled=True, min_strength=options["min_strength"], max_strength=options["max_strength"],
        always_downsample=always_downsample, probabilities=probabilities,
        **{key: options[key] for key in probabilities},
    )


def collect_pairs(rows, config, data_seed):
    """Use only the colleague's designated translator train and validation roles."""
    selected = {}
    for role in (TRAIN_ROLE, VALIDATION_ROLE):
        candidates = [
            row for row in rows
            if row["domain"] == "classic" and row["split"] == role
            and Path(row["image"]).parent.name not in config["exclude_classes"]
        ]
        candidates.sort(key=lambda row: row["sample_id"])
        if not candidates:
            raise ValueError(f"Manifest needs classic/{role} images for restoration")
        if role == VALIDATION_ROLE and config["validation_images"]:
            candidates = representative_frames(candidates, config["validation_images"], data_seed)
        selected[role] = candidates
    return selected


def representative_frames(rows, limit, seed):
    """Visit one frame per group per round when bounding validation cost."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    ordering = sorted(groups, key=lambda group: (seed_for(seed, group), group))
    ordered = [
        iter(sorted(groups[group], key=lambda row: seed_for(seed, row["sample_id"])))
        for group in ordering
    ]
    selected = []
    while ordered and len(selected) < limit:
        next_round = []
        for frames in ordered:
            frame = next(frames, None)
            if frame is None:
                continue
            selected.append(frame)
            if len(selected) == limit:
                return selected
            next_round.append(frames)
        ordered = next_round
    return selected


class AlwaysDownsample(SyntheticCapsuleDegradation):
    """Keep the legacy draw, using a twofold reduction when it draws factor one."""

    def _downsample(self, image, strength):
        reduced = super()._downsample(image, strength)
        if reduced is not image:
            return reduced
        return downsample_twice(image)


class SyntheticPairs(Dataset):
    def __init__(self, rows, config, seed, *, epoch=None):
        self.rows = rows
        self.size = config["image_size"]
        self.resize_mode = config.get("resize_mode", "letterbox")
        self.horizontal_flip = config["horizontal_flip"]
        self.vertical_flip = config.get("vertical_flip", False)
        self.seed = seed
        self.epoch = epoch
        degradation = DegradationConfig(**config["degradation"])
        if config.get("degradation_recipe") == "june_control":
            self.degrade = None  # The June recipe degrades complete batches on the training device.
        elif degradation.probabilities.get("downsample") == 1.0:
            self.degrade = AlwaysDownsample(degradation)
        else:
            self.degrade = SyntheticCapsuleDegradation(degradation)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        epoch, index = index if isinstance(index, tuple) else (self.epoch, index)
        row = self.rows[index]
        target, field = normalize_image(read_image(row), self.size, resize_mode=self.resize_mode)
        target = target[0]
        epoch_seed = seed_for(self.seed, "validation" if epoch is None else f"train:{epoch}")
        # The legacy degradation uses the CPU RNG. Preserve the caller's RNG
        # when there are no worker processes and key each draw to its frame.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed_for(epoch_seed, row["sample_id"]))
            if epoch is not None and self.horizontal_flip and torch.rand(()).item() < 0.5:
                target = target.flip(-1)
                top, left, height, width = field
                field = (top, self.size - width - left, height, width)
            if epoch is not None and self.vertical_flip and torch.rand(()).item() < 0.5:
                target = target.flip(-2)
                top, left, height, width = field
                field = (self.size - height - top, left, height, width)
            source = target if self.degrade is None else self.degrade(target)
        return source, target, torch.tensor(field)


class PairSampler(Sampler):
    """Pass the epoch with each index so one worker pool can serve both splits."""

    def __init__(self, train_count, validation_count, seed):
        self.train_count = train_count
        self.validation_count = validation_count
        self.seed = seed
        self.epoch = None  # Validation uses a fixed order and fixed degradation seeds.

    def __len__(self):
        return self.validation_count if self.epoch is None else self.train_count

    def __iter__(self):
        epoch = self.epoch
        if epoch is None:
            indices = range(self.train_count, self.train_count + self.validation_count)
        else:
            generator = torch.Generator().manual_seed(seed_for(self.seed, epoch))
            # Match the original shuffle, which drew the DataLoader base seed first.
            torch.empty((), dtype=torch.int64).random_(generator=generator)
            indices = torch.randperm(self.train_count, generator=generator).tolist()
        return ((epoch, index) for index in indices)


def prepare_manifest(inventory, destination, *, seed, assigned, audit):
    rows = read_manifest(inventory, assigned=assigned)
    if not assigned:
        rows = assign_splits(rows, seed)
    if audit:
        audit_files(rows)
    write_manifest(output_path(destination), rows)
    return split_summary(rows)
