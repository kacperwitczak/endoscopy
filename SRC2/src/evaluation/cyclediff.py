"""CycleDiff validation separates denoising, round trips, RGB and style proxies."""

import hashlib
import random
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from src.data.cycle_latents import LatentCache, freeze_foundation, original_tensor
from src.losses.cyclediff import structure_loss
from src.models.cyclediff_process import corrupt, time_shift, translate_latent
from src.utils.artifacts import output_directory
from src.utils.config import PROJECT_ROOT, write_json
from src.utils.images import image_from_tensor
from src.utils.seed import preserve_random_state


@contextmanager
def evaluating_cycle(networks):
    modes = {m: m.training for m in networks.modules()}
    networks.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes.items():
            module.training = mode


def summarize_metrics(rows):
    def average(values):
        keys = set.intersection(*(set(r["metrics"]) for r in values))
        return {
            k: float(np.mean([r["metrics"][k] for r in values])) for k in sorted(keys)
        }

    domains, classes = defaultdict(list), defaultdict(list)
    for row in rows:
        domains[row["domain"]].append(row)
        classes[(row["domain"], row.get("label", "unknown"))].append(row)
    per_domain = {d: average(v) for d, v in domains.items()}
    per_class = [
        {"domain": d, "label": label, "count": len(v), "mean": average(v)}
        for (d, label), v in sorted(classes.items())
    ]
    return {
        "per_image": rows,
        "mean": per_domain,
        "balanced_domain_mean": {
            k: float(np.mean([v[k] for v in per_domain.values()]))
            for k in next(iter(per_domain.values()))
        },
        "per_class": per_class,
        "macro_class_mean": {
            d: {
                k: float(np.mean([r["mean"][k] for r in per_class if r["domain"] == d]))
                for k in v
            }
            for d, v in per_domain.items()
        },
    }


def latent_validation(networks, cache, config, phase, split="validation"):
    from src.training.cyclediff import autocast

    device = next(networks.parameters()).device
    rows = []
    with preserve_random_state(device), evaluating_cycle(networks):
        torch.manual_seed(config["seed"])
        for domain, model, forward, backward in (
            (
                "CE",
                networks.ce,
                networks.forward_translator,
                networks.reverse_translator,
            ),
            (
                "ENDO",
                networks.endo,
                networks.reverse_translator,
                networks.forward_translator,
            ),
        ):
            indices = cache.domains[split][domain]
            size = config["validation_batch_size"]
            for start in range(0, len(indices), size):
                chosen = indices[start : start + size]
                z = cache.tensor(split, chosen).to(device)
                # Fixed stratified times, independent of batch size/order of domains.
                t = torch.tensor(
                    [0.125 + 0.25 * ((start + i) % 4) for i in range(len(chosen))],
                    device=device,
                )
                if config["diffusion"]["shifted"]:
                    t = time_shift(t, z[0].numel())
                noise = torch.randn_like(z)
                with autocast(config, device):
                    component, predicted_noise = model(corrupt(z, t, noise), t)
                    fake = forward(component, t) if phase == "joint" else component
                    cycle = backward(fake, t) if phase == "joint" else component
                    identity = backward(component, t) if phase == "joint" else component
                for i, index in enumerate(chosen):
                    metrics = {
                        "dm_component": float(
                            (component[i].float() + z[i]).square().mean()
                        ),
                        "dm_noise": float(
                            (predicted_noise[i].float() - noise[i]).square().mean()
                        ),
                        "cycle": float(
                            (cycle[i].float() - component[i].float()).abs().mean()
                        ),
                        "identity": float(
                            (identity[i].float() - component[i].float()).abs().mean()
                        ),
                        "structure": float(
                            structure_loss(component[i : i + 1], fake[i : i + 1])
                        ),
                    }
                    metrics["diffusion"] = metrics["dm_component"] + metrics["dm_noise"]
                    row = cache.records[split][index]
                    rows.append(
                        {
                            "path": row["path"],
                            "domain": domain,
                            "label": row.get("label"),
                            "time": float(t[i]),
                            "metrics": metrics,
                        }
                    )
    result = summarize_metrics(rows)
    mean = result["balanced_domain_mean"]
    result["score"] = (
        mean["diffusion"]
        if phase == "pretrain"
        else sum(
            config["losses"][k] * mean[k]
            for k in ("diffusion", "cycle", "identity", "structure")
        )
    )
    result.update(
        phase=phase,
        split=split,
        selection_is_diagnostic=True,
        clinical_validity_verified=False,
    )
    result["time_bins"] = {
        str(i): {
            "count": len(values),
            "diffusion": float(np.mean([r["metrics"]["diffusion"] for r in values])),
        }
        for i in range(4)
        if (values := [r for r in rows if min(3, int(r["time"] * 4)) == i])
    }
    return result


def fixed_indices(cache, config, split="validation"):
    result = []
    for domain in ("CE", "ENDO"):
        groups = defaultdict(list)
        for index in cache.domains[split][domain]:
            groups[cache.records[split][index].get("label", "unknown")].append(index)
        per_class = config.get("sample_per_class")
        if per_class is None:
            # Legacy configs keep the original total budget with class coverage.
            budget = config["sample_count"] // 2
            per_class = budget
        else:
            budget = None
        picked_by_class = []
        for label in sorted(groups):
            values = sorted(
                groups[label], key=lambda i: cache.records[split][i]["path"]
            )
            rng = random.Random(f"{config['seed']}:{split}:{domain}:{label}")
            rng.shuffle(values)
            chosen, used_groups, used_content = [], set(), set()
            while values and len(chosen) < per_class:
                # Prefer another known recording and avoid identical pixel hashes.
                # Missing ENDO IDs remain unknown; never invent them from filenames.
                preferred = []
                for index in values:
                    row = cache.records[split][index]
                    group = row.get("video_id") or row.get("patient_id")
                    content = row.get("pixel_sha256") or row["path"]
                    if content not in used_content and (
                        not group or group not in used_groups
                    ):
                        preferred.append(index)
                distinct = [
                    i
                    for i in values
                    if (
                        cache.records[split][i].get("pixel_sha256")
                        or cache.records[split][i]["path"]
                    )
                    not in used_content
                ]
                index = (preferred or distinct or values)[0]
                values.remove(index)
                row = cache.records[split][index]
                chosen.append(index)
                used_groups.add(row.get("video_id") or row.get("patient_id"))
                used_content.add(row.get("pixel_sha256") or row["path"])
            picked_by_class.append(chosen)
        if budget is None:
            result.extend(i for chosen in picked_by_class for i in chosen)
        else:
            result.extend(
                [
                    chosen[j]
                    for j in range(per_class)
                    for chosen in picked_by_class
                    if j < len(chosen)
                ][:budget]
            )
    return result


def translate(networks, z, config, direction, steps):
    from src.training.cyclediff import autocast

    with autocast(config, z.device):
        return translate_latent(
            z,
            *networks.translation_modules(direction),
            steps=steps,
            dimension=z[0].numel(),
            shifted=config["diffusion"]["shifted"],
        )


def save_gallery(path, images, captions):
    canvas = Image.new("RGB", (256 * len(images), 280), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (image, caption) in enumerate(zip(images, captions)):
        draw.text((i * 256 + 4, 5), caption, fill="black")
        canvas.paste(image_from_tensor(image), (i * 256, 24))
    canvas.save(path)


def preview_cycle(networks, ema, cache, config, output, foundation=None, joint=True):
    output = output_directory(output, require_empty=True)
    device = next(networks.parameters()).device
    if foundation is None:
        foundation = freeze_foundation(config, device)
    foundation.to(device).eval().requires_grad_(False)
    indices = fixed_indices(cache, config)
    details = []
    try:
        with (
            preserve_random_state(device),
            evaluating_cycle(networks),
            ema.apply(networks),
        ):
            for index in indices:
                row = cache.records["validation"][index]
                direction = "CE_TO_ENDO" if row["domain"] == "CE" else "ENDO_TO_CE"
                reverse = "ENDO_TO_CE" if direction == "CE_TO_ENDO" else "CE_TO_ENDO"
                z = cache.tensor("validation", [index]).to(device)
                raw, _ = original_tensor(row, config)
                reconstructed = foundation.decode(z)[0]
                translated = (
                    translate(
                        networks,
                        z,
                        config,
                        direction,
                        config["sampling"]["preview_steps"],
                    )
                    if joint
                    else z
                )
                cycle = (
                    translate(
                        networks,
                        translated,
                        config,
                        reverse,
                        config["sampling"]["preview_steps"],
                    )
                    if joint
                    else z
                )
                y, back = foundation.decode(translated)[0], foundation.decode(cycle)[0]
                label = re.sub(r"[^\w-]+", "_", row.get("label", "unknown")).strip("_")
                name = f"{row['domain']}_{label}_{index:06d}.png"
                save_gallery(
                    output / name,
                    [raw, reconstructed, y, back],
                    [
                        "Original",
                        "RAE",
                        "Translation (EMA)" if ema.modules else "Translation (live)",
                        "Round trip",
                    ],
                )
                details.append(
                    {
                        **row,
                        "sample": name,
                        "latent_change_l1": float((translated - z).abs().mean()),
                    }
                )
        write_json(
            output / "preview.json",
            {
                "images": details,
                "weights": "EMA" if ema.modules else "live",
                "phase": "joint" if joint else "pretrain_reconstruction_only",
                "sampling_steps": config["sampling"]["preview_steps"],
                "sample_per_class": config.get("sample_per_class"),
                "sample_count": len(details),
            },
        )
    finally:
        foundation.cpu()
    return foundation


def load_cycle(checkpoint, device, config=None):
    from src.models.cyclediff import CycleNetworks
    from src.utils.files import file_hash

    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if state.get("format") not in (
        "cyclediff_v1",
        "cyclediff_inference_v1",
    ):
        raise ValueError("Not a CycleDiff checkpoint")
    if state["phase"] != "joint":
        raise ValueError(
            "Translation requires a joint-trained checkpoint; pretrain has no learned translators"
        )
    saved = state["config"]
    if config is not None and any(
        saved.get(k) != v for k, v in config.items() if k != "device"
    ):
        raise ValueError("Inference configuration differs from the checkpoint")
    for key in ("weights", "decoder_checkpoint"):
        if (
            file_hash(PROJECT_ROOT / saved["generator"][key])
            != saved["generator"][key + "_sha256"]
        ):
            raise ValueError("Inference foundation differs from pinned weights")
    networks = CycleNetworks(saved, discriminators=False)
    if state["format"] == "cyclediff_inference_v1":
        for name, module in networks.generators().items():
            module.load_state_dict(state["generators"][name], strict=True)
    else:
        for name, module in networks.generators().items():
            prefix = name + "."
            weights = {
                k[len(prefix) :]: v
                for k, v in state["networks"].items()
                if k.startswith(prefix)
            }
            if state["ema"]["weights"]:
                weights = state["ema"]["weights"][name]
            module.load_state_dict(weights, strict=True)
    networks.to(device).eval().requires_grad_(False)
    return networks, saved


def infer_cycle(
    checkpoint,
    records,
    output,
    device="cuda:0",
    direction="CE_TO_ENDO",
    steps=None,
    config=None,
):
    if not records or len({r["path"] for r in records}) != len(records):
        raise ValueError("Cycle inference requires nonempty unique input records")
    if direction not in ("CE_TO_ENDO", "ENDO_TO_CE"):
        raise ValueError("Unknown CycleDiff direction")
    if steps is not None and (
        isinstance(steps, bool) or not isinstance(steps, int) or steps < 2
    ):
        raise ValueError("Cycle inference needs at least two steps")
    networks, saved = load_cycle(checkpoint, device, config)
    foundation = freeze_foundation(saved, device)
    output = output_directory(output, require_empty=True)
    mapping = []
    with torch.inference_mode():
        for row in records:
            source, geometry = original_tensor(row, saved)
            z = foundation.encode(source[None].to(device))
            translated = translate(
                networks, z, saved, direction, steps or saved["sampling"]["steps"]
            )
            predicted = foundation.decode(translated)[0]
            name = hashlib.sha256(row["path"].encode()).hexdigest()[:24] + ".png"
            image_from_tensor(predicted).save(output / name)
            mapping.append(
                {
                    **row,
                    "generated_path": str(output / name),
                    "geometry": geometry,
                    "direction": direction,
                }
            )
    write_json(
        output / "mapping.json",
        {
            "model": "cyclediff",
            "checkpoint": str(Path(checkpoint).resolve()),
            "direction": direction,
            "config": saved,
            "records": mapping,
        },
    )
    return output


def rgb_metrics(source, prediction, geometry, lpips=None):
    from skimage.metrics import structural_similarity

    from src.metrics.reconstruction import reconstruction_metrics

    _, full = reconstruction_metrics(source, (prediction + 1) / 2, lpips)
    x, y = (
        source.float().add(1).div(2).clamp(0, 1),
        prediction.float().add(1).div(2).clamp(0, 1),
    )
    mask = (x > 12 / 255).any(dim=1)[0]
    if int(mask.sum()) < 9:
        raise ValueError("No visible field in input image")
    diff = (x - y).abs()[0].mean(0)
    full["pixel_l1_field"] = float(diff[mask].mean())
    _, ssim_map = structural_similarity(
        x[0].permute(1, 2, 0).cpu().numpy(),
        y[0].permute(1, 2, 0).cpu().numpy(),
        channel_axis=2,
        data_range=1,
        full=True,
    )
    # Exclude windows touching black pixels/padding from field SSIM and edges.
    valid = F.avg_pool2d(mask[None, None].float(), 7, stride=1, padding=3)[0, 0] == 1
    full["ssim_field"] = (
        float(torch.from_numpy(ssim_map.mean(-1)).to(mask.device)[valid].mean())
        if bool(valid.any())
        else float(full["ssim"])
    )
    from src.losses.edge_loss import Sobel

    sobel = Sobel().to(source.device)
    edge = (sobel(x * 2 - 1) - sobel(y * 2 - 1)).abs().mean(dim=1)[0]
    full["edge_l1_field"] = (
        float(edge[valid].mean()) if bool(valid.any()) else float(full["edge_l1"])
    )
    full["field_fraction"] = float(mask.float().mean())
    for channel, name in enumerate(("r", "g", "b")):
        full[f"field_mean_{name}"] = float(y[0, channel][mask].mean())
        full[f"field_std_{name}"] = float(y[0, channel][mask].std(unbiased=False))
        full[f"source_field_mean_{name}"] = float(x[0, channel][mask].mean())
        full[f"source_field_std_{name}"] = float(
            x[0, channel][mask].std(unbiased=False)
        )
    if lpips is not None:
        left, top = geometry["offset"]
        width, height = geometry["resized"]
        full["lpips_field_bbox"] = float(
            lpips(
                source[:, :, top : top + height, left : left + width],
                prediction.clamp(-1, 1)[:, :, top : top + height, left : left + width],
            ).mean()
        )
    return full


def evaluate_cycle(
    checkpoint, config, split="validation", output=None, device=None, per_class=0
):
    if split not in ("validation", "test") or per_class < 0:
        raise ValueError("Choose validation/test; per-class 0 evaluates all")
    from src.losses.reconstruction_lpips import load_reconstruction_lpips
    from src.utils.artifacts import create_run

    device = device or config["device"]
    networks, saved = load_cycle(checkpoint, device, config)
    cache = LatentCache(saved)
    foundation = freeze_foundation(saved, device)
    perceptual, _ = load_reconstruction_lpips(saved["perceptual"], device)
    out = (
        output_directory(output, require_empty=True)
        if output
        else create_run(
            PROJECT_ROOT / "outputs/cycle_evaluation",
            saved["name"],
            saved,
            {"checkpoint": str(checkpoint), "split": split},
        )
    )
    rows = []
    counts = defaultdict(int)
    try:
        with torch.inference_mode():
            for index, row in enumerate(cache.records[split]):
                key = (row["domain"], row.get("label"))
                if per_class and counts[key] >= per_class:
                    continue
                counts[key] += 1
                direction = "CE_TO_ENDO" if row["domain"] == "CE" else "ENDO_TO_CE"
                reverse = "ENDO_TO_CE" if direction == "CE_TO_ENDO" else "CE_TO_ENDO"
                z = cache.tensor(split, [index]).to(device)
                source, geometry = original_tensor(row, saved)
                source = source[None].to(device)
                reconstructed = foundation.decode(z)
                translated = translate(
                    networks, z, saved, direction, saved["sampling"]["steps"]
                )
                cycle = translate(
                    networks, translated, saved, reverse, saved["sampling"]["steps"]
                )
                prediction, roundtrip = (
                    foundation.decode(translated),
                    foundation.decode(cycle),
                )
                metrics = rgb_metrics(source, prediction, geometry, perceptual)
                baseline = rgb_metrics(source, reconstructed, geometry, perceptual)
                cycle_rgb = rgb_metrics(source, roundtrip, geometry, perceptual)
                metrics.update({"baseline_" + k: v for k, v in baseline.items()})
                metrics.update({"cycle_" + k: v for k, v in cycle_rgb.items()})
                metrics["latent_cycle_l1"] = float((cycle - z).abs().mean())
                metrics["latent_change_l1"] = float((translated - z).abs().mean())
                rows.append({**row, "metrics": metrics})
                folder = out / "samples"
                folder.mkdir(exist_ok=True)
                save_gallery(
                    folder / f"{index:06d}_{row['domain']}.png",
                    [x[0] for x in (source, reconstructed, prediction, roundtrip)],
                    ["Original", "RAE baseline", "Translation", "Round trip"],
                )
                if len(rows) % 50 == 0:
                    print(f"Cycle evaluation: {len(rows)}", flush=True)
        result = summarize_metrics(rows)
        # Explicit unpaired appearance proxy; not a pathology/content score.
        result["style_proxy"] = {}
        for domain, target in (("CE", "ENDO"), ("ENDO", "CE")):
            source_mean, target_mean = result["mean"][domain], result["mean"][target]
            before = np.mean(
                [
                    abs(
                        source_mean[f"source_field_mean_{c}"]
                        - target_mean[f"source_field_mean_{c}"]
                    )
                    for c in "rgb"
                ]
            )
            after = np.mean(
                [
                    abs(
                        source_mean[f"field_mean_{c}"]
                        - target_mean[f"source_field_mean_{c}"]
                    )
                    for c in "rgb"
                ]
            )
            result["style_proxy"][domain] = {
                "source_to_target_rgb_mean_distance": float(before),
                "translation_to_target_rgb_mean_distance": float(after),
            }
        result.update(
            split=split,
            sampling_steps=saved["sampling"]["steps"],
            clinical_validity_verified=False,
            style_metrics_are_proxies=True,
            validation_already_used_for_decoder_selection=True,
        )
        write_json(out / "metrics.json", result)
        return out
    finally:
        cache.close()
