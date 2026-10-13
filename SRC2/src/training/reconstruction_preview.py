"""Small fixed previews between validation passes; never select checkpoints."""

import random
from contextlib import nullcontext

from src.data.sampling import choose_class_samples
from src.evaluation.reconstruction_streaming import assess
from src.utils.config import write_json
from src.utils.seed import preserve_random_state


def preview_rows(rows, count, seed):
    representatives = choose_class_samples({"validation": rows}, "validation", 1, seed)[
        0
    ]
    rng = random.Random(seed)
    selected = []
    for domain, quota in (("CE", (count + 1) // 2), ("ENDO", count // 2)):
        candidates = [r for r in representatives if r["domain"] == domain]
        chosen = rng.sample(candidates, min(quota, len(candidates)))
        used = {r["path"] for r in chosen}
        remaining = [r for r in rows if r["domain"] == domain and r["path"] not in used]
        chosen += rng.sample(remaining, min(quota - len(chosen), len(remaining)))
        selected.extend(chosen)
    return selected


def save_preview(network, rows, prep, config, output, step, epoch, ema=None):
    with (
        preserve_random_state(config["device"]),
        ema.apply(network.decoder) if ema else nullcontext(),
    ):
        # Avoid Windows worker startup for a small gallery and omit LPIPS.
        metrics = assess(network, rows, prep, {**config, "workers": 0}, output=output)
        write_json(
            output / "preview.json",
            {
                "step": step,
                "epoch": epoch,
                "source_split": "validation",
                "sample_count": len(rows),
                "weights": "EMA" if ema else "live",
                "selection_metric": False,
                "images": [r["path"] for r in rows],
                "preview_mean": metrics["mean"],
            },
        )
    print(
        f"Saved reconstruction preview: {len(rows)} images at step {step}: {output}",
        flush=True,
    )
