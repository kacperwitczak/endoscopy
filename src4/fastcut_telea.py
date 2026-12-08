"""Prepare HyperKvasir overlays once for matched FastCUT runs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.endo_cut_translate.config import DataConfig
from src.endo_translate.utils import list_images

from .paths import SRC4, output_path, sha256
from .telea import TeleaSettings, clean_rgb, overlay_mask


def prepare(hyperkvasir, output):
    hyperkvasir, output = hyperkvasir.resolve(), output_path(output)
    paths = list_images(hyperkvasir, exclude_classes=DataConfig().target_exclude_classes)
    if not paths:
        raise ValueError(f"No training images in {hyperkvasir}")
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    settings = TeleaSettings()
    repaired, examples = {}, []
    for index, path in enumerate(paths, 1):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        cleaned, mask = clean_rgb(rgb, "ENDO", settings)
        if mask.any():
            relative = path.relative_to(hyperkvasir)
            target = output / "images" / relative.with_name(relative.name + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cleaned).save(target)
            repaired[str(path)] = {
                "image": str(target), "mask_pixels": int(np.count_nonzero(mask)),
                "redetected": bool(overlay_mask(cleaned, "ENDO", settings).any()),
            }
            if len(examples) < 8:
                examples.append((Image.fromarray(rgb), Image.fromarray(cleaned)))
        if index % 1000 == 0:
            print(f"Telea {index}/{len(paths)}. Repaired {len(repaired)}.", flush=True)
    if examples:
        sheet = Image.new("RGB", (880, 440), "#191d24")
        for index, pair in enumerate(examples):
            x, y = 220 * (index % 4), 220 * (index // 4)
            for column, image in enumerate(pair):
                thumb = ImageOps.contain(image, (106, 216))
                sheet.paste(thumb, (x + 110 * column + 2, y + (220 - thumb.height) // 2))
        sheet.save(output / "original_then_telea.png")
    report = {
        "root": str(hyperkvasir), "frames": len(paths), "repaired": len(repaired),
        "redetected": sum(row["redetected"] for row in repaired.values()),
        "recipe_sha256": sha256(SRC4 / "telea.py"), "opencv": cv2.__version__, "entries": repaired,
    }
    (output / "mapping.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({key: value for key, value in report.items() if key != "entries"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyperkvasir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.hyperkvasir, args.output)


if __name__ == "__main__":
    main()
