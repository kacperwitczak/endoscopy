"""Frozen polyp segmentation before/after translation; no evaluator training."""

import csv
import gc
import hashlib
import html
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import label as connected_components

from src.data.preprocessing import (
    PreprocessConfig,
    load_rgb,
    normalize,
    preprocess,
    transform_mask,
)
from src.evaluation.inference import infer
from src.models.generators.gastronet_rae import create_gastronet_rae
from src.models.polyp_segmenter import load_polyp_segmenter, segment_image
from src.utils.config import PROJECT_ROOT, digest, write_json, write_yaml
from src.utils.files import file_hash
from src.utils.images import image_from_tensor
from src.utils.seed import seed_everything


def select_images(manifest, selection, seed, exclude_paths=(), exclude_hashes=()):
    split = selection["split"]
    if split == "train" and selection.get("exploratory_train") is not True:
        raise ValueError("Train selection requires exploratory_train: true")
    count = selection["per_class"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("per_class must be a positive integer")
    selected, counts = [], []
    for domain, split_name, names in [
        ("CE", split, selection["ce_labels"]),
        ("ENDO", selection["endo_control_split"], selection["endo_control_labels"]),
    ]:
        for name in names:
            rows = sorted(
                (
                    r
                    for r in manifest["splits"][split_name]
                    if r["domain"] == domain
                    and r["label"] == name
                    and not r.get("error")
                    and r["path"] not in exclude_paths
                    and r.get("file_sha256") not in exclude_hashes
                ),
                key=lambda r: r["path"],
            )
            if not rows:
                raise ValueError(
                    f"No {domain}/{name} images in {split_name} after exclusions"
                )
            chosen = random.Random(f"{seed}:{domain}:{name}:{split_name}").sample(
                rows, min(count, len(rows))
            )
            selected.extend([{**r, "source_split": split_name} for r in chosen])
            counts.append(
                {
                    "domain": domain,
                    "label": name,
                    "split": split_name,
                    "available": len(rows),
                    "selected": len(chosen),
                }
            )
    if len({r["path"] for r in selected}) != len(selected):
        raise ValueError("Repeated paths in segmentation selection")
    return selected, counts


def binary_overlap(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Mask geometry mismatch")
    intersection = int(np.count_nonzero(a & b))
    total, union = int(a.sum() + b.sum()), int(np.count_nonzero(a | b))
    # Empty/empty predictions are not evidence of lesion preservation.
    return {
        "dice": 2 * intersection / total if total else None,
        "iou": intersection / union if union else None,
        "both_empty": total == 0,
    }


def prediction_stats(probability, mask):
    probability, mask = np.asarray(probability), np.asarray(mask, dtype=bool)
    if (
        probability.shape != mask.shape
        or probability.ndim != 2
        or not np.isfinite(probability).all()
    ):
        raise ValueError("Invalid probability/mask geometry or nonfinite probability")
    if np.any(probability < 0) or np.any(probability > 1):
        raise ValueError("Probability outside [0,1]")
    positions = np.argwhere(mask)
    centroid = positions.mean(axis=0).tolist() if len(positions) else None
    _, components = connected_components(mask)
    return {
        "area_pixels": int(mask.sum()),
        "area_fraction": float(mask.mean()),
        "max_probability": float(probability.max()),
        "mean_probability": float(probability.mean()),
        "components": int(components),
        "centroid_row_col": centroid,
    }


def overlay(image, mask):
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    pixels[mask] = 0.55 * pixels[mask] + 0.45 * np.array(
        [255, 30, 30], dtype=np.float32
    )
    return Image.fromarray(pixels.round().clip(0, 255).astype(np.uint8))


def evaluate_polyp(config, output=None):
    seed_everything(config["seed"])
    device = config.get("device", "cpu")
    threshold = config.get("threshold", 0.5)
    if isinstance(threshold, bool) or not 0 < threshold < 1:
        raise ValueError("threshold must be in (0,1)")
    gallery_rows = config.get("gallery_rows", 4)
    if (
        isinstance(gallery_rows, bool)
        or not isinstance(gallery_rows, int)
        or gallery_rows < 1
    ):
        raise ValueError("gallery_rows must be a positive integer")
    checkpoint_path = (PROJECT_ROOT / config["translation_checkpoint"]).resolve()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    translation_config = checkpoint["config"]
    preprocessing = PreprocessConfig(**translation_config.get("preprocessing", {}))
    selection = config["selection"]
    manifest = json.loads(
        (PROJECT_ROOT / selection["splits"]).read_text(encoding="utf-8")
    )
    excluded_paths, excluded_hashes = set(), set()
    if selection.get("exclude_translator_training_images"):
        training_manifest = json.loads(
            (PROJECT_ROOT / translation_config["splits"]).read_text(encoding="utf-8")
        )
        if digest(training_manifest) != checkpoint["provenance"]["split_digest"]:
            raise ValueError("Translator training manifest changed since checkpoint")
        excluded_paths = {r["path"] for r in training_manifest["splits"]["train"]}
        excluded_hashes = {
            r["file_sha256"] for r in training_manifest["splits"]["train"]
        }
    del checkpoint
    records, counts = select_images(
        manifest, selection, config["seed"], excluded_paths, excluded_hashes
    )
    for row in records:
        if file_hash(row["path"]) != row["file_sha256"]:
            raise ValueError(f"Image changed since audit: {row['path']}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = (
        PROJECT_ROOT / output
        if output
        else PROJECT_ROOT / "outputs/segmentation" / f"polyp_{stamp}"
    ).resolve()
    if not target.is_relative_to(PROJECT_ROOT.resolve()) or (
        target.exists() and any(target.iterdir())
    ):
        raise ValueError("Output must be an empty directory inside SRC2")
    target.mkdir(parents=True, exist_ok=True)
    write_yaml(target / "config.yaml", config)
    write_json(
        target / "selection.json",
        {
            "records": records,
            "counts": counts,
            "digest": digest(records),
            "source_manifest_digest": digest(manifest),
            "excluded_translator_train_images": len(excluded_paths),
        },
    )
    images = {}
    (target / "originals").mkdir()
    for row in records:
        image, geometry = preprocess(load_rgb(row["path"]), preprocessing)
        key = hashlib.sha256(row["path"].encode()).hexdigest()[:24]
        original = target / "originals" / f"{key}.png"
        image.save(original)
        images[row["path"]] = {"CE" if row["domain"] == "CE" else "ENDO": str(original)}
    ce = [r for r in records if r["domain"] == "CE"]
    print(
        f"Translation inference: {len(ce)} CE images; {len(records) - len(ce)} ENDO controls",
        flush=True,
    )
    translated = infer(
        checkpoint_path, ce, target / "translated", device, selection["split"]
    )
    for row in translated["records"]:
        images[row["path"]]["FastCUT_RAE"] = row["generated_path"]
    gc.collect()
    torch.cuda.empty_cache()
    network = (
        create_gastronet_rae(config["reconstruction"], device)
        .eval()
        .requires_grad_(False)
    )
    (target / "reconstructed").mkdir()
    with torch.inference_mode():
        for row in ce:
            image = load_rgb(images[row["path"]]["CE"])
            tensor = torch.from_numpy(normalize(image)).unsqueeze(0).to(device)
            path = target / "reconstructed" / Path(images[row["path"]]["CE"]).name
            image_from_tensor(network(tensor)[0]).save(path)
            images[row["path"]]["RAE"] = str(path)
    del network
    gc.collect()
    torch.cuda.empty_cache()
    model, provenance = load_polyp_segmenter(
        PROJECT_ROOT / config["assets_lock"], device
    )
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    print(
        "Frozen SSL4GIE inference (no training): CE, RAE, FastCUT/RAE, ENDO controls",
        flush=True,
    )
    all_rows, paired_rows = [], []
    overlays = defaultdict(dict)
    (target / "segmentation").mkdir()
    for index, row in enumerate(records, 1):
        key = Path(next(iter(images[row["path"]].values()))).stem
        masks, metrics = {}, {}
        reference = None
        if row.get("mask_path"):
            original, geometry = preprocess(load_rgb(row["path"]), preprocessing)
            with Image.open(row["mask_path"]) as mask_image:
                reference = (
                    np.asarray(transform_mask(mask_image.convert("L"), geometry)) > 127
                )
        variants = ["CE", "RAE", "FastCUT_RAE"] if row["domain"] == "CE" else ["ENDO"]
        for variant in variants:
            image_path = images[row["path"]][variant]
            image = load_rgb(image_path)
            probability, mask = segment_image(model, image, device, threshold)
            stem = target / "segmentation" / f"{key}_{variant}"
            np.save(str(stem) + "_probability.npy", probability, allow_pickle=False)
            Image.fromarray((mask * 255).astype(np.uint8)).save(str(stem) + "_mask.png")
            shown = overlay(image, mask)
            overlay_path = str(stem) + "_overlay.png"
            shown.save(overlay_path)
            from matplotlib import colormaps

            heat = (
                (colormaps["magma"](probability)[..., :3] * 255)
                .round()
                .astype(np.uint8)
            )
            Image.fromarray(heat).save(str(stem) + "_probability.png")
            overlays[row["path"]][variant] = overlay_path
            stats = prediction_stats(probability, mask)
            metrics[variant], masks[variant] = stats, mask
            item = {
                "path": row["path"],
                "label": row["label"],
                "domain": row["domain"],
                "source_split": row["source_split"],
                "variant": variant,
                "input_sha256": row["file_sha256"],
                "image_path": image_path,
                "image_sha256": file_hash(image_path),
                "mask_path": str(stem) + "_mask.png",
                "probability_path": str(stem) + "_probability.npy",
                "overlay_path": overlay_path,
                "threshold": threshold,
                **stats,
            }
            if reference is not None:
                item["ground_truth_overlap"] = binary_overlap(reference, mask)
                item["ground_truth_sha256"] = file_hash(row["mask_path"])
            all_rows.append(item)
        if row["domain"] == "CE":
            for variant in ("RAE", "FastCUT_RAE"):
                consistency = binary_overlap(masks["CE"], masks[variant])
                a, b = metrics["CE"], metrics[variant]
                paired_rows.append(
                    {
                        "path": row["path"],
                        "label": row["label"],
                        "variant": variant,
                        "prediction_consistency": consistency,
                        "area_fraction_change": b["area_fraction"] - a["area_fraction"],
                        "centroid_shift_pixels": float(
                            np.linalg.norm(
                                np.subtract(
                                    a["centroid_row_col"], b["centroid_row_col"]
                                )
                            )
                        )
                        if a["centroid_row_col"] and b["centroid_row_col"]
                        else None,
                    }
                )
        if index % 16 == 0:
            print(f"Segmentation: {index}/{len(records)} images", flush=True)
    write_json(target / "predictions.json", all_rows)
    write_json(target / "prediction_changes.json", paired_rows)
    with (target / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        flat = [
            {k: v for k, v in r.items() if k != "ground_truth_overlap"}
            for r in all_rows
        ]
        keys = list(dict.fromkeys(k for r in flat for k in r))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(flat)
    summary = []
    for domain, label, variant in sorted(
        {(r["domain"], r["label"], r["variant"]) for r in all_rows}
    ):
        rows = [
            r
            for r in all_rows
            if (r["domain"], r["label"], r["variant"]) == (domain, label, variant)
        ]
        summary.append(
            {
                "domain": domain,
                "label": label,
                "variant": variant,
                "count": len(rows),
                "images_with_nonempty_prediction": sum(
                    r["area_pixels"] > 0 for r in rows
                ),
                "mean_area_fraction": float(
                    np.mean([r["area_fraction"] for r in rows])
                ),
                "mean_max_probability": float(
                    np.mean([r["max_probability"] for r in rows])
                ),
            }
        )
    result = {
        "count": len(records),
        "class_counts": counts,
        "summary": summary,
        "segmenter": provenance,
        "translation_checkpoint": translated["checkpoint"],
        "translation_sha256": translated["checkpoint_sha256"],
        "reconstruction_decoder_sha256": file_hash(
            PROJECT_ROOT / config["reconstruction"]["decoder_checkpoint"]
        ),
        "manual_mask_count": sum(bool(r.get("mask_path")) for r in records),
        "limitations": [
            "Polyp segmenter only; other CE pathology classes are exploratory stress tests.",
            "CE train images are exploratory, even when exact translator training frames are excluded.",
            "ENDO controls may overlap authors Kvasir-SEG training images; they are not a held-out score.",
            "Prediction consistency is not accuracy or proof of pathology preservation; empty/empty overlap is null.",
            "Threshold 0.5 is fixed; probabilities are never normalized per image.",
            "No classifier or segmenter was trained or finetuned.",
        ],
    }
    write_json(target / "results.json", result)
    (target / "galleries").mkdir()
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["domain"], row["label"])].append(row)
    for group_index, ((domain, name), rows) in enumerate(sorted(grouped.items()), 1):
        variants = ["CE", "RAE", "FastCUT_RAE"] if domain == "CE" else ["ENDO"]
        for page, start in enumerate(range(0, len(rows), gallery_rows), 1):
            chunk = rows[start : start + gallery_rows]
            canvas = Image.new("RGB", (256 * len(variants), 290 * len(chunk)), "white")
            draw = ImageDraw.Draw(canvas)
            for y, row in enumerate(chunk):
                for x, variant in enumerate(variants):
                    shown = load_rgb(overlays[row["path"]][variant]).resize((256, 256))
                    canvas.paste(shown, (x * 256, y * 290 + 34))
                    draw.text(
                        (x * 256 + 4, y * 290 + 3), f"{name} / {variant}", fill="black"
                    )
                    draw.text(
                        (x * 256 + 4, y * 290 + 17),
                        f"{row['source_split']} | fixed threshold {threshold}",
                        fill="black",
                    )
            canvas.save(target / "galleries" / f"{group_index:02d}_{page:02d}.png")
    cards = []
    for row in records:
        variants = ["CE", "RAE", "FastCUT_RAE"] if row["domain"] == "CE" else ["ENDO"]
        cells = []
        for variant in variants:
            item = next(
                r
                for r in all_rows
                if r["path"] == row["path"] and r["variant"] == variant
            )

            def relative(path):
                return html.escape(
                    Path(path).relative_to(target).as_posix(), quote=True
                )

            heat_path = item["probability_path"].replace(".npy", ".png")
            cells.append(
                f'<div><b>{variant}</b><br><img src="{relative(item["image_path"])}">'
                f'<img src="{relative(item["overlay_path"])}"><img src="{relative(heat_path)}">'
                f"<br>Area: {item['area_fraction']:.2%}; max p: {item['max_probability']:.3f}</div>"
            )
        cards.append(
            f"<section><h3>{html.escape(row['label'])} / {row['domain']} / {row['source_split']}</h3>"
            f'<small>{html.escape(row["path"])}</small><div class="row">'
            + "".join(cells)
            + "</div></section>"
        )
    (target / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Frozen polyp segmentation</title>'
        "<style>body{font-family:system-ui;background:#eee;margin:24px}.row{display:flex;gap:16px;flex-wrap:wrap}"
        "img{width:220px;display:block}section{background:white;padding:16px;margin:16px 0}small{word-break:break-all}</style>"
        "<h1>CE / RAE / FastCUT-RAE — frozen polyp evaluator</h1>"
        "<p>Each column: input, predicted polyp overlay, probability map (fixed 0–1 scale). "
        f"Exploratory predictions; manual masks: {result['manual_mask_count']}. "
        "Prediction consistency is not diagnostic accuracy. No evaluator training.</p>"
        + "".join(cards),
        encoding="utf-8",
    )
    print(f"Frozen segmentation comparison: {target}", flush=True)
    return {
        "output": str(target),
        "count": len(records),
        "manual_mask_count": result["manual_mask_count"],
    }
