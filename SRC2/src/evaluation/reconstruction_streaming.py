"""Streaming reconstruction metrics, class/domain summaries and fixed galleries."""

import numpy as np
import torch

from src.data.reconstruction_training import make_loader
from src.evaluation.reconstruction import evaluate
from src.losses.edge_loss import Sobel
from src.utils.modes import evaluating
from src.utils.seed import preserve_random_state


def summarize(values):
    if not values:
        raise ValueError("No reconstruction metric rows")
    keys = [
        k
        for k in ("pixel_l1", "ssim", "edge_l1", "psnr_db", "lpips", "clipped_fraction")
        if k in values[0]
    ]

    def average(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    domains = {d: [] for d in ("CE", "ENDO")}
    classes = {}
    for row in values:
        if row["domain"] in domains:
            domains[row["domain"]].append(row)
        key = (row["domain"], row.get("label") or "(unlabelled)")
        classes.setdefault(key, []).append(row)
    means = {
        "all": average(values),
        **{d: average(rows) for d, rows in domains.items() if rows},
    }
    per_class = [
        {
            "domain": d,
            "label": label,
            "count": len(classes[(d, label)]),
            "mean": average(classes[(d, label)]),
        }
        for d, label in sorted(classes)
    ]
    macro = {
        d: {
            k: float(np.mean([r["mean"][k] for r in per_class if r["domain"] == d]))
            for k in keys
        }
        for d in domains
        if domains[d]
    }
    balanced = {
        k: float(np.mean([means[d][k] for d in ("CE", "ENDO") if d in means]))
        for k in keys
    }
    return {
        "per_image": values,
        "mean": means,
        "per_class": per_class,
        "macro_class_mean": macro,
        "balanced_domain_mean": balanced,
    }


def assess(
    network,
    rows,
    prep,
    config,
    perceptual=None,
    output=None,
    *,
    progress_every=0,
    sample_indices=None,
):
    """No full-data feature cache. Metric data and fixed gallery use same pipeline."""
    values = []
    sobel = Sobel().to(config["device"])
    next_progress = progress_every
    with (
        evaluating(network, perceptual),
        preserve_random_state(config["device"]),
        torch.no_grad(),
    ):
        for x, ids in make_loader(rows, prep, config):
            x = x.to(config["device"], non_blocking=True)
            latent = network(x, [11], encode_only=True)[0].detach()
            cache = {
                "records": [rows[i] for i in ids.tolist()],
                "images": x,
                "latents": latent,
            }
            values.extend(
                evaluate(
                    network,
                    cache,
                    config["device"],
                    output,
                    config["batch_size"],
                    perceptual,
                    index_offset=len(values),
                    sample_indices=sample_indices,
                    sobel=sobel,
                )["per_image"]
            )
            if progress_every and (
                len(values) >= next_progress or len(values) == len(rows)
            ):
                print(f"Validation: {len(values)}/{len(rows)} images", flush=True)
                next_progress = (len(values) // progress_every + 1) * progress_every
    return summarize(values)
