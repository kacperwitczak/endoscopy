"""Prepare Telea copies once for FastCUT source and target frames."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from endo_pipeline.src.endo_pipeline.config import ArtifactRemovalConfig
from endo_pipeline.src.endo_pipeline.data import artifacts
from endo_pipeline.src.endo_pipeline.data.transforms import image_to_tensor
from src.endo_cut_translate.config import DataConfig
from src.endo_translate.utils import list_images

from .paths import output_path, sha256
from .telea import TeleaSettings


DETECTOR = ArtifactRemovalConfig(enabled=True)
DETECTOR_ID = "endo_pipeline_both_lower_corners"


def corner_mask(image):
    result = artifacts.remove_corner_artifacts(image_to_tensor(image), DETECTOR)
    return (result.valid_mask[0].numpy() == 0).astype(np.uint8) * 255


def repair(image, mask, radius):
    rgb = np.asarray(image)
    cleaned = cv2.inpaint(rgb, mask, radius, cv2.INPAINT_TELEA)
    cleaned[mask == 0] = rgb[mask == 0]
    return Image.fromarray(cleaned)


def corner_name(mask):
    width = mask.shape[1]
    return "+".join(side for side, part in (
        ("left", mask[:, :width // 2]), ("right", mask[:, width // 2:]),
    ) if part.any())


def save_examples(examples, output):
    samples = [(side, before, after) for side in ("left", "right", "left+right")
               for before, after in examples[side]]
    if not samples:
        return
    labels = {"left": "Lewy róg", "right": "Prawy róg", "left+right": "Oba rogi"}
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(name, 17)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size=17)
        labels = {"left": "Lewy dolny", "right": "Prawy dolny", "left+right": "Oba rogi"}
    columns = 3
    width, height = 354, 188
    sheet = Image.new("RGB", (columns * width, ((len(samples) + columns - 1) // columns) * height), "#1b2028")
    draw = ImageDraw.Draw(sheet)
    for index, (side, before, after) in enumerate(samples):
        x, y = width * (index % columns), height * (index // columns)
        draw.text((x + 8, y + 7), labels[side], font=font, fill="white")
        for column, (caption, image) in enumerate((("Przed", before), ("Po Telei", after))):
            left = x + 8 + 171 * column
            draw.text((left, y + 31), caption, font=font, fill="#cfdce8")
            thumb = ImageOps.contain(image, (164, 128))
            sheet.paste(thumb, (left + (164 - thumb.width) // 2, y + 53))
    sheet.save(output / "original_then_telea.png")


def prepare(hyperkvasir, output, *, capsule_manifest=None):
    output = output_path(output)
    if capsule_manifest is None:
        hyperkvasir = hyperkvasir.resolve()
        paths = list_images(hyperkvasir, exclude_classes=DataConfig().target_exclude_classes)
    else:
        capsule_manifest = capsule_manifest.resolve()
        with capsule_manifest.open(encoding="utf-8", newline="") as stream:
            paths = list(dict.fromkeys(Path(row["path"]).resolve() for row in csv.DictReader(stream)))
    if not paths:
        raise ValueError(f"No training images in {hyperkvasir or capsule_manifest}")
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    settings = TeleaSettings()
    repaired, examples = {}, defaultdict(list)
    for index, path in enumerate(paths, 1):
        with Image.open(path) as source:
            image = source.convert("RGB")
        mask = corner_mask(image)
        if mask.any():
            side = corner_name(mask)
            cleaned = repair(image, mask, settings.radius)
            relative = (path.relative_to(hyperkvasir) if capsule_manifest is None
                        else Path(path.parent.name) / f"{index:06d}_{path.name}")
            target = output / "images" / relative.with_name(relative.name + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            cleaned.save(target)
            repaired[str(path)] = {
                "image": str(target), "mask_pixels": int(np.count_nonzero(mask)), "corners": side,
                "redetected": bool(corner_mask(cleaned).any()),
            }
            if len(examples[side]) < 3:
                examples[side].append((image, cleaned))
        if index % 1000 == 0:
            print(f"Telea {index}/{len(paths)}. Repaired {len(repaired)}.", flush=True)
    save_examples(examples, output)
    report = {
        "root": str(hyperkvasir) if hyperkvasir is not None else None,
        "capsule_manifest": str(capsule_manifest) if capsule_manifest is not None else None,
        "capsule_manifest_sha256": sha256(capsule_manifest) if capsule_manifest is not None else None,
        "frames": len(paths), "repaired": len(repaired),
        "redetected": sum(row["redetected"] for row in repaired.values()),
        "corners": dict(Counter(row["corners"] for row in repaired.values())),
        "detector": DETECTOR_ID, "detector_sha256": sha256(Path(artifacts.__file__)),
        "detector_settings": {key: value for key, value in asdict(DETECTOR).items() if key != "cache_dir"},
        "inpaint": "opencv_telea", "radius": settings.radius,
        "recipe_sha256": sha256(Path(__file__)), "opencv": cv2.__version__, "entries": repaired,
    }
    (output / "mapping.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({key: value for key, value in report.items() if key != "entries"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hyperkvasir", type=Path)
    source.add_argument("--capsule-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.hyperkvasir, args.output, capsule_manifest=args.capsule_manifest)


if __name__ == "__main__":
    main()
