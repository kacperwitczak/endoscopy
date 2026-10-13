"""Frozen official RAE reconstruction metrics and CE image galleries."""

import importlib.metadata
import json
import math
import platform
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.data.preprocessing import PreprocessConfig, load_rgb, normalize, preprocess
from src.data.sampling import choose_class_samples
from src.data.splits import validate_splits
from src.metrics.reconstruction import reconstruction_metrics
from src.models.rae import load_rae
from src.utils.config import PROJECT_ROOT, write_json, write_yaml
from src.utils.files import file_hash
from src.utils.images import image_from_tensor
from src.utils.seed import seed_everything


def prepare_sample(config):
    sampling = config["sampling"]
    manifest = PROJECT_ROOT / sampling["splits"]
    source = json.loads(manifest.read_text(encoding="utf-8"))
    splits = source.get("splits", source)
    name = sampling["split"]
    rows, counts = choose_class_samples(
        splits, name, sampling["per_class"], config["seed"]
    )
    prep = PreprocessConfig(**config["preprocessing"])
    if prep.size != 256:
        raise ValueError("This pretrained RAE reconstructs 256x256 images")
    images, geometries = [], []
    for row in rows:
        if file_hash(row["path"]) != row["file_sha256"]:
            raise ValueError(f"Image differs from the original audit: {row['path']}")
        image, geometry = preprocess(load_rgb(row["path"]), prep, training=False)
        images.append(torch.from_numpy(normalize(image)))
        geometries.append(geometry)
    cache = {name: {"records": rows, "images": torch.stack(images)}}
    selected = {name: {"records": rows, "geometry": geometries}}
    info = {
        "method": "up to per_class samples, without replacement, deterministic per domain/class",
        "splits_sha256": file_hash(manifest),
        "policy": source.get("policy"),
        "class_counts": counts,
    }
    return cache, selected, {"preprocessing": config["preprocessing"]}, info


def summarize(rows):
    groups = {
        "all": rows,
        **{d: [r for r in rows if r["domain"] == d] for d in ("CE", "ENDO")},
    }
    keys = ("pixel_l1", "ssim", "edge_l1", "psnr_db", "clipped_fraction")
    return {
        domain: {k: float(np.mean([r[k] for r in group])) for k in keys}
        for domain, group in groups.items()
        if group
    }


def evaluate_rae(model, caches, device, output, save_tensors=True, log_every=1):
    model.eval()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Zero-shot RAE must be entirely frozen")
    results, predictions = {}, {}
    latent_shape = None
    with torch.inference_mode():
        for name, cache in caches.items():
            target = output / "samples" / name
            target.mkdir(parents=True, exist_ok=True)
            rows, outputs = [], []
            for index, row in enumerate(cache["records"]):
                x = cache["images"][index : index + 1].to(device)
                z = model.encode((x + 1) / 2)
                if z.shape != (1, 768, 16, 16) or not torch.isfinite(z).all():
                    raise ValueError("Unexpected or non-finite official RAE latent")
                latent_shape = list(z.shape)
                raw = model.decode(z)
                y, metrics = reconstruction_metrics(x, raw)
                rows.append(
                    {**{k: row.get(k) for k in ("path", "domain", "label")}, **metrics}
                )
                x, y = x[0].cpu(), y[0].cpu()
                if save_tensors:
                    outputs.append(y)
                canvas = Image.new("RGB", (768, 280), "white")
                draw = ImageDraw.Draw(canvas)
                for col, (title, tensor) in enumerate(
                    zip(
                        (
                            "Input",
                            "Official RAE (zero-shot)",
                            "Absolute RGB difference",
                        ),
                        (x, y, (x - y).abs() - 1),
                    )
                ):
                    canvas.paste(image_from_tensor(tensor), (col * 256, 24))
                    draw.text((col * 256 + 4, 5), title, fill="black")
                canvas.save(target / f"{index:03d}_{row['domain']}.png")
                if (index + 1) % log_every == 0 or index + 1 == len(cache["records"]):
                    print(
                        f"{name} {index + 1}/{len(cache['records'])} {row['domain']}: SSIM={metrics['ssim']:.4f}",
                        flush=True,
                    )
            classes = sorted(
                {(row["domain"], row.get("label") or "(unlabelled)") for row in rows}
            )
            per_class = []
            for domain, label in classes:
                group = [
                    row
                    for row in rows
                    if row["domain"] == domain
                    and (row.get("label") or "(unlabelled)") == label
                ]
                per_class.append(
                    {
                        "domain": domain,
                        "label": label,
                        "count": len(group),
                        "mean": summarize(group)["all"],
                    }
                )
            results[name] = {
                "per_image": rows,
                "mean": summarize(rows),
                "per_class": per_class,
                "macro_class_mean": {
                    domain: {
                        key: float(
                            np.mean(
                                [
                                    c["mean"][key]
                                    for c in per_class
                                    if c["domain"] == domain
                                ]
                            )
                        )
                        for key in ("pixel_l1", "ssim", "edge_l1", "psnr_db")
                    }
                    for domain in ("CE", "ENDO")
                    if any(c["domain"] == domain for c in per_class)
                },
            }
            if save_tensors:
                predictions[name] = torch.stack(outputs).numpy()
    if save_tensors:
        np.savez_compressed(output / "reconstructions.npz", **predictions)
    return results, latent_shape


def choose_ce_examples(splits, per_class, seed):
    """Visualization only: prefer validation, fill missing CE classes from train."""
    if isinstance(per_class, bool) or not isinstance(per_class, int) or per_class < 1:
        raise ValueError("CE examples per_class must be a positive integer")
    validate_splits(splits)
    groups = {}
    for name in ("validation", "train"):
        for row in splits[name]:
            if row["domain"] == "CE" and not row.get("error"):
                groups.setdefault(row.get("label") or "(unlabelled)", {}).setdefault(
                    name, []
                ).append(row)
    selected = {}
    for label, by_split in sorted(groups.items()):
        chosen, seen = [], set()
        for name in ("validation", "train"):
            rows = sorted(
                (row for row in by_split.get(name, []) if row["path"] not in seen),
                key=lambda row: row["path"],
            )
            count = min(per_class - len(chosen), len(rows))
            picks = random.Random(f"{seed}:ce_examples:{label}:{name}").sample(
                rows, count
            )
            chosen.extend({"split": name, "record": row} for row in picks)
            seen.update(row["path"] for row in picks)
        selected[label] = chosen
    if not selected:
        raise ValueError("No CE examples available in train/validation")
    return selected


def export_ce_examples(model, config, output, device):
    """Separate visual appendix, no additional metrics or training."""
    settings = config["ce_examples"]
    manifest = PROJECT_ROOT / settings["splits"]
    source = json.loads(manifest.read_text(encoding="utf-8"))
    selected = choose_ce_examples(
        source.get("splits", source), settings["per_class"], config["seed"]
    )
    prep_config = config["preprocessing"]
    prep = PreprocessConfig(**prep_config)
    if prep.size != 256:
        raise ValueError("Pretrained RAE examples require size 256")
    model.eval()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("CE examples require a frozen RAE")
    target = output / "ce_examples"
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "status.json", {"status": "generating"})
    manifest_rows = []
    with torch.inference_mode():
        for class_index, (label, entries) in enumerate(selected.items(), 1):
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_") or "unlabelled"
            folder = target / f"{class_index:02d}_{slug}"
            folder.mkdir(parents=True, exist_ok=True)
            count = len(entries)
            gallery = Image.new("RGB", (1024, 40 + 280 * math.ceil(count / 4)), "white")
            pairs = Image.new("RGB", (1024, 40 + 280 * math.ceil(count / 2)), "white")
            ImageDraw.Draw(gallery).text(
                (8, 12), f"{label}: {count} reconstructed CE images", fill="black"
            )
            ImageDraw.Draw(pairs).text(
                (8, 12), f"{label}: Input | RAE, two examples per row", fill="black"
            )
            for index, entry in enumerate(entries):
                row = entry["record"]
                if file_hash(row["path"]) != row["file_sha256"]:
                    raise ValueError(
                        f"CE gallery image differs from audit: {row['path']}"
                    )
                image, geometry = preprocess(
                    load_rgb(row["path"]), prep, training=False
                )
                x = torch.from_numpy(normalize(image)).unsqueeze(0).to(device)
                raw = model((x + 1) / 2)
                if raw.shape != x.shape or not torch.isfinite(raw).all():
                    raise ValueError("Invalid RAE gallery reconstruction")
                reconstruction = image_from_tensor(raw[0].clamp(0, 1) * 2 - 1)
                filename = f"{index + 1:02d}_{entry['split']}.png"
                reconstruction.save(folder / filename)
                gx, gy = (index % 4) * 256, 40 + (index // 4) * 280
                gallery.paste(reconstruction, (gx, gy + 24))
                ImageDraw.Draw(gallery).text(
                    (gx + 4, gy + 4), f"{index + 1}: {entry['split']}", fill="black"
                )
                px, py = (index % 2) * 512, 40 + (index // 2) * 280
                pairs.paste(image, (px, py + 24))
                pairs.paste(reconstruction, (px + 256, py + 24))
                ImageDraw.Draw(pairs).text(
                    (px + 4, py + 4),
                    f"{index + 1}: {entry['split']} - Input | RAE",
                    fill="black",
                )
                manifest_rows.append(
                    {
                        "label": label,
                        "source_split": entry["split"],
                        "source_path": row["path"],
                        "source_sha256": row["file_sha256"],
                        "geometry": geometry,
                        "generated_path": str((folder / filename).relative_to(target)),
                        "generated_sha256": file_hash(folder / filename),
                    }
                )
            gallery.save(folder / "reconstructed_grid.png")
            pairs.save(folder / "input_vs_rae.png")
            print(f"CE gallery: {label}, {count} examples", flush=True)
    write_json(
        target / "manifest.json",
        {
            "settings": settings,
            "seed": config["seed"],
            "preprocessing": prep_config,
            "source_splits_sha256": file_hash(manifest),
            "records": manifest_rows,
            "visualization_only": True,
            "clipping": "RGB [0,1], saved as uint8 PNG",
        },
    )
    write_json(
        target / "status.json",
        {"status": "completed", "classes": len(selected), "images": len(manifest_rows)},
    )
    return target


def run_rae_reconstruction(config):
    if config.get("name") != Path(config.get("name", "")).name or not config.get(
        "name"
    ):
        raise ValueError("Run name must be a single path component")
    seed_everything(config["seed"])
    device = torch.device(config["device"])
    log_every = config.get("log_every", 1)
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 1:
        raise ValueError("log_every must be a positive integer")
    caches, selected, sample_config, sampling_info = prepare_sample(config)
    output = (
        PROJECT_ROOT
        / "outputs/rae_reconstruction"
        / (
            config["name"]
            + "_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
    )
    output.mkdir(parents=True)
    write_yaml(output / "config.yaml", config)
    write_json(output / "selected_images.json", selected)
    write_json(output / "sampling.json", sampling_info)
    write_json(output / "status.json", {"status": "loading"})
    start = time.monotonic()
    try:
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
        model, lock = load_rae(PROJECT_ROOT / config["assets_lock"], device)
        versions = {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "safetensors",
                "numpy",
                "scikit-image",
            )
        }
        provenance = {
            "assets_lock": lock,
            "selection_sha256": file_hash(output / "selected_images.json"),
            "sampling": sampling_info,
            "sample_config": sample_config,
            "versions": versions,
            "python": platform.python_version(),
            "device": str(device),
            "precision": "float32",
            "seed": config["seed"],
            "source_sha256": {
                str(Path(path).relative_to(PROJECT_ROOT)): file_hash(path)
                for path in (
                    Path(__file__),
                    PROJECT_ROOT / "src/models/rae.py",
                    PROJECT_ROOT / "src/cli/commands/check_rae.py",
                )
            },
            "parameters": sum(p.numel() for p in model.parameters()),
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
        }
        write_json(output / "provenance.json", provenance)
        write_json(output / "status.json", {"status": "evaluating"})
        results, shape = evaluate_rae(
            model, caches, device, output, config.get("save_tensors", True), log_every
        )
        if config.get("ce_examples"):
            export_ce_examples(model, config, output, device)
        result = {
            "diagnostic_only": True,
            "clinical_experiment": False,
            "trained_steps": 0,
            "rae": results,
            "latent_shape": shape,
            "protocol": {
                "input": "deterministic aspect-preserving RGB 256x256 preprocessing",
                "encoder": "official DINOv2-B/14 with 4 registers, affine-free final LayerNorm, bicubic resize to 224",
                "decoder": "official ViTXL_n08 pretrained on ImageNet, eval mode, no noise",
                "clipping": "raw RGB reported; clipped to [0,1] for ALL metrics and saved images",
                "splits": "train/validation names describe data origin; neither trains RAE",
                "selection": sampling_info["method"]
                + "; no test-set evaluation or checkpoint selection",
                "save_tensors": config.get("save_tensors", True),
            },
            "seconds_including_loading_and_visuals": time.monotonic() - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else None,
        }
        write_json(output / "metrics.json", result)
        write_json(output / "status.json", {"status": "completed"})
        print(f"Results: {output}", flush=True)
        print(
            json.dumps(
                {name: group["mean"] for name, group in results.items()}, indent=2
            ),
            flush=True,
        )
    except Exception as error:
        write_json(
            output / "status.json",
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
        )
        raise
    return output
