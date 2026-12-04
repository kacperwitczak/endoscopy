"""Compare inference settings on paired ENDO validation and a fixed CE gallery."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch

from benchamarks.shared.manifest import read_manifest

from .config import build_model
from .data import VALIDATION_ROLE, PairSampler, SyntheticPairs, collect_pairs, control_degradation_options, seed_for
from .degradation import degrade_control_batch
from .inference import checked_restore, read_checkpoint
from .paths import output_path, sha256
from .telea_cache import cleaned_pairs
from .training import make_loader
from .validation_ce import prepare_capsule_preview, render_class_panel


STRENGTHS = (0.25, 0.35, 0.45, 0.65)
STEPS = (10, 20, 40)


@torch.inference_mode()
def evaluate(checkpoint, destination, device, endo_images):
    state = read_checkpoint(checkpoint)
    config, epoch = state["config"], state["epoch"]
    if config["method"] != "unet":
        raise ValueError("This sweep requires a SRC4 U-Net checkpoint")
    data = config["data"]
    manifest = Path(data["manifest"])
    digest = sha256(manifest)
    if digest != state["manifest_sha256"]:
        raise ValueError("The training manifest has changed")
    rows = read_manifest(manifest)
    selected = collect_pairs(rows, {**data, "validation_images": endo_images}, data["seed"])
    val = {VALIDATION_ROLE: selected[VALIDATION_ROLE]}
    if data.get("telea_cache"):
        val, cache_digest = cleaned_pairs(val, data, digest)
        if cache_digest != data["telea_cache_manifest_sha256"]:
            raise ValueError("The Telea cache has changed")
    val = val[VALIDATION_ROLE]
    with (destination / "evaluation_frames.json").open("w", encoding="utf-8") as handle:
        json.dump([row["sample_id"] for row in val], handle, indent=2)
    preview = prepare_capsule_preview(rows, config, destination, per_class=2)
    if preview is None:
        raise ValueError("The manifest has no capsule preview frames")
    model = build_model(config, device).eval()
    model.load_state_dict(state["model"], strict=True)
    del state
    dataset = SyntheticPairs(val, data, data["seed"])
    loader = make_loader(dataset, {**config["training"], "workers": 0}, device, data["seed"],
                         sampler=PairSampler(0, len(val), data["seed"]))
    recipe = control_degradation_options(data)
    variants = list(product(STRENGTHS, STEPS))
    totals = torch.zeros((len(variants), 3), device=device)
    pixels = gradient_pixels = 0
    device_indices = [device.index or 0] if device.type == "cuda" else []
    for batch, (source, target, _) in enumerate(loader):
        target = target.to(device, non_blocking=True)
        source = source.to(device, non_blocking=True)
        if recipe is not None:
            with torch.random.fork_rng(devices=device_indices):
                generator = (torch.cuda.default_generators[device_indices[0]] if device_indices
                             else torch.random.default_generator)
                generator.manual_seed(seed_for(data["seed"], f"june-validation:{batch}"))
                source = degrade_control_batch(target, recipe)
        pixels += target.numel()
        width, height = target.shape[-1], target.shape[-2]
        gradient_pixels += target.numel() // (height * width) * (height * (width - 1) + width * (height - 1))
        for index, (strength, steps) in enumerate(variants):
            prediction = checked_restore(model, source, steps, seed_for(data["seed"], batch),
                                         img2img_strength=strength)
            error = (prediction - target) * 0.5
            totals[index, 0] += error.abs().sum()
            totals[index, 1] += error.square().sum()
            totals[index, 2] += error.diff(dim=-1).abs().sum() + error.diff(dim=-2).abs().sum()
        print(f"ENDO {min((batch + 1) * config['training']['batch_size'], len(val))}/{len(val)}", flush=True)

    scores = [
        {"strength": strength, "steps": steps, "rgb_l1": l1 / pixels, "rgb_mse": mse / pixels,
         "gradient_l1": gradient / gradient_pixels}
        for (strength, steps), (l1, mse, gradient) in zip(variants, totals.cpu().tolist())
    ]
    scores.sort(key=lambda result: (result["rgb_l1"], result["steps"], result["strength"]))
    best = scores[0]
    near_best = [row for row in scores if row["rgb_l1"] <= best["rgb_l1"] * 1.01]
    fastest = min(near_best, key=lambda row: (row["steps"], row["rgb_l1"]))
    report = {"checkpoint": str(checkpoint), "epoch": epoch, "endo_images": len(val),
              "ce_images": len(preview.images), "best_rgb_l1": best, "fastest_within_one_percent": fastest,
              "results": scores}
    path = destination / "results.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    for strength in STRENGTHS:
        columns = [preview.images]
        for steps in STEPS:
            columns.append(torch.cat([
                checked_restore(model, image.to(device), steps, seed_for(data["seed"], f"capsule-preview:{index}"),
                                img2img_strength=strength).cpu()
                for index, image in enumerate(preview.images.split(1))
            ]))
        comparisons = torch.stack(columns, dim=1).add(1).mul(0.5)
        for i in range(0, len(comparisons), 14):
            panel = render_class_panel(comparisons[i:i+14], preview.labels[i:i+14],
                                       ["Klatka CE", *(f"{strength:.2f} / {n} DDIM" for n in STEPS)])
            panel.save(destination / f"ce_szum_{round(strength * 100):03d}_plansza_{i//14 + 1}.png")
        print(f"CE strength {strength:.2f} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--endo-images", type=int, default=128)
    args = parser.parse_args()
    if args.endo_images < 1:
        parser.error("--endo-images must be positive")
    torch.set_num_threads(2)
    destination = output_path(args.output)
    destination.mkdir(parents=True)
    evaluate(args.checkpoint.resolve(), destination, torch.device(args.device), args.endo_images)


if __name__ == "__main__":
    main()
