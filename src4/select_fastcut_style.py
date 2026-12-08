"""Screen HyperKvasir images for a coherent FastCUT target palette."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.stats import rankdata

from .data import seed_for
from .paths import REPO, output_path
from .telea import TeleaSettings, overlay_mask


REFERENCE = {"bbps-2-3", "cecum", "ileum", "pylorus", "retroflex-rectum", "retroflex-stomach", "z-line"}
ATTRIBUTE_FIELDS = ("sharpness", "shadow_fraction", "glare_fraction", "lightness", "a", "b", "local_red_delta")
SIZE = 160
Y, X = np.ogrid[:SIZE, :SIZE]
CENTRE = (X - 79.5) ** 2 + (Y - 79.5) ** 2 < 70**2
OVERLAY_SETTINGS = TeleaSettings()


def measurements(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC))
    if overlay_mask(rgb, "ENDO", OVERLAY_SETTINGS).any():
        return "overlay"
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    light, red, yellow = cv2.split(lab)
    field = CENTRE & (light > 14) & (light < 94)
    if field.sum() < CENTRE.sum() / 2:
        return "dark_or_clipped"
    luminance_edges = cv2.Laplacian(light, cv2.CV_32F)[field]
    sharpness = float(np.quantile(np.abs(luminance_edges), 0.90))
    red_smooth = cv2.GaussianBlur(red, (9, 9), 0)[field]
    return (
        sharpness, float(np.mean(light[CENTRE] <= 14)), float(np.mean(light[CENTRE] >= 94)),
        float(np.median(light[field])), float(np.median(red[field])), float(np.median(yellow[field])),
        float(np.quantile(red_smooth, 0.92) - np.median(red_smooth)),
    )


def quotas(groups, total):
    size = sum(map(len, groups.values()))
    ideal = {label: len(rows) * total / size for label, rows in groups.items()}
    quota = {label: math.floor(n) for label, n in ideal.items()}
    for label in sorted(groups, key=lambda x: (quota[x] - ideal[x], x))[:total - sum(quota.values())]:
        quota[label] += 1
    return quota


def rank(rows, palette, spread, pathology):
    def percentile(key, sign=1):
        return rankdata([sign * row[key] for row in rows]) / len(rows)

    colours = np.array([[row["lightness"], row["a"], row["b"]] for row in rows])
    distance = np.linalg.norm((colours - palette) / spread, axis=1)
    colour = rankdata(-distance) / len(rows)
    quality = (0.50 * percentile("sharpness") + 0.30 * percentile("shadow_fraction", -1)
               + 0.20 * percentile("glare_fraction", -1))
    scores = (0.50 * quality + 0.35 * colour + 0.15 * percentile("local_red_delta") if pathology
              else 0.55 * quality + 0.45 * colour)
    for row, score, gap in zip(rows, scores, distance, strict=True):
        row["rank_score"] = float(score)
        row["palette_distance"] = float(gap)
    return sorted(rows, key=lambda row: (-row["rank_score"], row["image"]))


def gallery(destination, curated, control, seed):
    tile = 154
    canvas = Image.new("RGB", (16 + 8 * (tile + 6), 58 + 4 * (tile + 45)), "#151a22")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
        title = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        font = ImageFont.load_default(size=15)
        title = ImageFont.load_default(size=20)
    draw.text((12, 12), "HyperKvasir | próbki z puli stylu", font=title, fill="white")
    for index, (pool, subset, heading) in enumerate((
        (curated, "reference", "Wybrane | tło referencyjne"),
        (control, "reference", "Losowe | tło referencyjne"),
        (curated, "pathology", "Wybrane | patologie"),
        (control, "pathology", "Losowe | patologie"),
    )):
        y = 52 + index * (tile + 45)
        draw.text((12, y), heading, font=font, fill="#dbe9f5")
        candidates = [row for row in pool if row["bucket"] == subset]
        for i, row in enumerate(sorted(candidates, key=lambda r: seed_for(seed, r["id"]))[:8]):
            x = 12 + i * (tile + 6)
            with Image.open(row["image"]) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (tile, tile))
            canvas.paste(thumb, (x + (tile - thumb.width) // 2, y + 20))
            label = row["label"].replace("ulcerative-colitis-", "UC ")
            draw.text((x, y + tile + 20), label, font=font, fill="#dbe9f5")
    canvas.save(destination)


def run(root, destination, seed, telea_map=None):
    root = root.resolve()
    destination = output_path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    groups = {"reference": defaultdict(list), "pathology": defaultdict(list)}
    skipped = Counter()
    repaired = {}
    if telea_map is not None:
        mapping = json.loads(telea_map.read_text(encoding="utf-8"))
        if Path(mapping["root"]) != root:
            raise ValueError("Telea mapping was prepared for another HyperKvasir root")
        repaired = mapping["entries"]
    overlay_list = REPO / "datasets/hyper_kvasir_turquoise_artifacts.txt"
    known_overlays = ({Path(line.strip()).name.casefold() for line in overlay_list.read_text(
        encoding="utf-8-sig").splitlines() if line.strip()} if overlay_list.is_file() else set())
    for path in sorted(root.rglob("*.jpg")):
        label = path.parent.name
        if label in REFERENCE:
            bucket = "reference"
        elif path.parent.parent.name == "pathological-findings" and not label.startswith("dyed-"):
            bucket = "pathology"
        else:
            continue
        cleaned = repaired.get(str(path))
        if path.name.casefold() in known_overlays and cleaned is None:
            skipped["overlay_list"] += 1
            continue
        if cleaned is not None and cleaned.get("redetected"):
            skipped["overlay_after_telea"] += 1
            continue
        values = measurements(Path(cleaned["image"]) if cleaned else path)
        if isinstance(values, str):
            skipped[values] += 1
            continue
        groups[bucket][label].append(dict(image=str(path), id=path.relative_to(root).as_posix(), label=label,
                                          bucket=bucket, telea_repair=bool(cleaned),
                                          **dict(zip(ATTRIBUTE_FIELDS, values, strict=True))))

    reference = [row for group in groups["reference"].values() for row in group
                 if row["shadow_fraction"] <= 0.10 and row["glare_fraction"] <= 0.08]
    colours = np.array([[row["lightness"], row["a"], row["b"]] for row in reference])
    palette = np.median(colours, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(colours - palette), axis=0), [7, 4, 4])
    curated, control = [], []
    for bucket, budget in (("reference", 1200), ("pathology", 800)):
        for label, count in quotas(groups[bucket], budget).items():
            rows = groups[bucket][label]
            curated.extend(rank(rows, palette, spread, pathology=(bucket == "pathology"))[:count])
            control.extend(sorted(rows, key=lambda row: seed_for(seed, row["id"]))[:count])

    for name, rows in (("curated", curated), ("random_matched", control)):
        with (destination / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    gallery(destination / "comparison.png", curated, control, seed)
    report = {"seed": seed, "scanned_candidates": sum(len(rows) for group in groups.values() for rows in group.values()),
              "excluded": dict(skipped), "target_lab": palette.tolist(),
              "curated_telea_frames": sum(row["telea_repair"] for row in curated),
              "counts_by_class": dict(Counter(row["label"] for row in curated))}
    for name, rows in (("curated", curated), ("random_matched", control)):
        report[name] = {bucket: {
            "frames": len(items),
            **{metric: float(np.median([row[metric] for row in items]))
               for metric in ("sharpness", "palette_distance", "local_red_delta", "shadow_fraction", "glare_fraction")},
        } for bucket in groups if (items := [row for row in rows if row["bucket"] == bucket])}
    (destination / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--telea-map", type=Path, help="Rank repaired views while keeping original IDs and paths")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.root, args.output, args.seed, args.telea_map)


if __name__ == "__main__":
    main()
