"""Explicit RGB, conservative optional border crop and aspect-preserving resize.

Square padding preserves the entire visible field. It introduces black padding,
which must be reviewed as a potential domain cue before baseline training.
No color normalization or histogram matching is performed.
"""

import hashlib
import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.utils.validation import finite_number, integer


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 256
    crop_black_border: bool = False
    black_threshold: int = 12
    border_occupancy: float = 0.1
    horizontal_flip: bool = False
    max_crop_fraction: float = 0.0
    geometry: str = "pad"

    def __post_init__(self):
        if self.geometry not in ("pad", "rae"):
            raise ValueError("geometry must be pad or rae")
        if self.geometry == "rae" and (
            self.crop_black_border or self.horizontal_flip or self.max_crop_fraction
        ):
            raise ValueError(
                "Official RAE geometry does not use border crop, flip or fractional crop"
            )
        integer(self.size, "size")
        integer(self.black_threshold, "black_threshold", minimum=0)
        finite_number(self.max_crop_fraction, "max_crop_fraction", 0, 0.1)
        finite_number(self.border_occupancy, "border_occupancy", 0, 1)
        if self.black_threshold > 255 or not 0 < self.border_occupancy < 1:
            raise ValueError("Invalid border detector thresholds")
        if not isinstance(self.horizontal_flip, bool) or not isinstance(
            self.crop_black_border, bool
        ):
            raise ValueError("Crop/flip flags must be boolean")


def load_rgb(path, expected_sha256=None):
    source = path
    if expected_sha256 is not None:
        # Verify the exact bytes decoded by Pillow, without reopening the file.
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError(f"Image changed: differs from expected SHA256: {path}")
        source = BytesIO(data)
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def field_bbox(image, threshold=12, occupancy=0.1):
    pixels = np.asarray(image.convert("RGB"))
    nonblack = pixels.max(axis=2) > threshold
    rows = np.flatnonzero(nonblack.mean(axis=1) >= occupancy)
    cols = np.flatnonzero(nonblack.mean(axis=0) >= occupancy)
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, image.width, image.height)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def preprocess(image, config=PreprocessConfig(), training=False, rng=None):
    rng = rng if rng is not None else random
    image = ImageOps.exif_transpose(image).convert("RGB")
    if config.geometry == "rae":
        from src.data.rae_preprocessing import preprocess_rae

        return preprocess_rae(image, config.size, training, rng)
    bbox = (0, 0, image.width, image.height)
    if config.crop_black_border:
        bbox = field_bbox(image, config.black_threshold, config.border_occupancy)
    image = image.crop(bbox)
    augmentation = {"flip": False, "crop": (0, 0, image.width, image.height)}
    if training and config.max_crop_fraction:
        # At most 10% removed from each dimension; synchronized mask transform below.
        dx = int(image.width * rng.uniform(0, config.max_crop_fraction))
        dy = int(image.height * rng.uniform(0, config.max_crop_fraction))
        left, top = rng.randint(0, dx), rng.randint(0, dy)
        crop = (left, top, image.width - dx + left, image.height - dy + top)
        image = image.crop(crop)
        augmentation["crop"] = crop
    if training and config.horizontal_flip and rng.random() < 0.5:
        image = ImageOps.mirror(image)
        augmentation["flip"] = True
    scale = config.size / max(image.size)
    resized = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(resized, Image.Resampling.BICUBIC)
    offset = ((config.size - resized[0]) // 2, (config.size - resized[1]) // 2)
    canvas = Image.new("RGB", (config.size, config.size))
    canvas.paste(image, offset)
    geometry = {
        "field_bbox": bbox,
        **augmentation,
        "resized": resized,
        "offset": offset,
        "size": config.size,
    }
    return canvas, geometry


def transform_mask(mask, geometry):
    mask = mask.crop(geometry["field_bbox"])
    if "pre_resize" in geometry:
        mask = mask.resize(geometry["pre_resize"], Image.Resampling.NEAREST)
    mask = mask.crop(geometry["crop"])
    if geometry["flip"]:
        mask = ImageOps.mirror(mask)
    mask = mask.resize(geometry["resized"], Image.Resampling.NEAREST)
    canvas = Image.new(mask.mode, (geometry["size"], geometry["size"]), 0)
    canvas.paste(mask, geometry["offset"])
    return canvas


def normalize(image):
    array = np.array(image, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
    return np.ascontiguousarray(array)
