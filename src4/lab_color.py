"""Statistical CIELAB colour transfer without learning an image generator."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .data import seed_for


def describe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[..., 0]
    h, w = light.shape
    y, x = np.ogrid[:h, :w]
    foreground = ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2 < 0.44 ** 2) & (light > 14) & (light < 94)
    pixels = lab[foreground]
    if len(pixels) < 64:
        return lab, None
    q25, median, q75 = np.quantile(pixels, [0.25, 0.50, 0.75], axis=0)
    return lab, (median, q75 - q25)


def fit(reference, profile):
    images = [path for path in reference.rglob("*.jpg") if not path.parent.name.startswith("dyed-")]
    images.sort(key=lambda path: (seed_for(42, path.relative_to(reference).as_posix()), path))
    stats = []
    for path in images[:2048]:
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB").resize((96, 96), Image.Resampling.BICUBIC),
                             dtype=np.float32) / 255
        _, summary = describe(rgb)
        if summary is not None:
            stats.append(summary)
    if not stats:
        raise ValueError(f"No usable HyperKvasir reference images in {reference}")
    centre, spread = np.median(stats, axis=0)
    profile.write_text(json.dumps({"reference": str(reference), "frames": len(stats), "strength": 0.6,
                                   "centre": centre.tolist(), "spread": spread.tolist()}, indent=2),
                       encoding="utf-8")


def transfer(rgb, profile):
    lab, stats = describe(rgb)
    if stats is None:
        return rgb
    centre, spread = stats
    scale = np.clip(np.asarray(profile["spread"]) / np.maximum(spread, [4, 3, 3]), 0.7, 1.4)
    shift = np.clip(np.asarray(profile["centre"]) - centre, [-30, -20, -35], [30, 20, 35])
    delta = (lab - centre) * (scale - 1) + shift
    light = lab[..., :1]
    weight = np.minimum(np.clip((light - 5) / 12, 0, 1), np.clip((99 - light) / 6, 0, 1))
    corrected = (lab + weight * profile["strength"] * delta).astype(np.float32)
    corrected[..., 0] = corrected[..., 0].clip(0, 100)
    return cv2.cvtColor(corrected, cv2.COLOR_LAB2RGB)


def translate_lab(rows, profile_path, destination):
    cv2.setNumThreads(1)
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    destination.mkdir()
    result = []
    for index, row in enumerate(rows):
        target = destination / f"{index:05d}.png"
        with Image.open(row["image"]) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
        normalized = transfer(rgb, profile)
        Image.fromarray(np.rint(normalized.clip(0, 1) * 255).astype(np.uint8)).save(target, compress_level=1)
        result.append(dict(row, image=str(target)))
        if len(result) % 500 == 0 or len(result) == len(rows):
            print(f"CIELAB: {len(result)}/{len(rows)} training frames", flush=True)
    return result
