"""One-time, train-only visual selection, balanced across available video groups."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.preprocessing import load_rgb
from src.utils.validation import finite_number, integer


def diverse_indices(features, groups, limit, minimum_distance):
    """Round-robin farthest-point selection within videos; never refill near duplicates."""
    features = np.asarray(features, dtype=np.float32)
    if (
        features.ndim != 2
        or len(features) != len(groups)
        or not np.isfinite(features).all()
    ):
        raise ValueError("Invalid diversity descriptors")
    integer(limit, "diversity limit")
    finite_number(minimum_distance, "minimum RMS distance", 0, 1)
    buckets = defaultdict(list)
    for index, group in enumerate(groups):
        buckets[group].append(index)
    states = []
    for group in sorted(buckets):
        ids = np.array(buckets[group])
        values = features[ids]
        center_distances = np.mean((values - values.mean(0)) ** 2, axis=1)
        states.append(
            [ids, values, np.full(len(ids), np.inf), int(center_distances.argmin())]
        )
    selected = []
    while states and len(selected) < limit:
        active = []
        for ids, values, distances, candidate in states:
            if len(selected) == limit:
                break
            if distances[candidate] < minimum_distance**2:
                continue
            selected.append(int(ids[candidate]))
            new_distances = np.mean((values - values[candidate]) ** 2, axis=1)
            np.minimum(distances, new_distances, out=distances)
            distances[candidate] = -1
            candidate = int(distances.argmax())
            if distances[candidate] >= minimum_distance**2:
                active.append([ids, values, distances, candidate])
        states = active
    return selected


def select_diverse_training(rows, caps, thumbnail_size=16, minimum_distance=0.04):
    integer(thumbnail_size, "thumbnail_size", minimum=8)
    selected = {
        r["path"] for r in rows if r["domain"] != "CE" or r.get("label") not in caps
    }
    reports, previews = [], {}
    for label, limit in caps.items():
        integer(limit, f"caps.{label}")
        candidates = sorted(
            [r for r in rows if r["domain"] == "CE" and r.get("label") == label],
            key=lambda r: r["path"],
        )
        if not candidates:
            raise ValueError(f"No train images for capped class: {label}")
        features, groups = [], []
        for index, row in enumerate(candidates):
            image = load_rgb(row["path"], expected_sha256=row["file_sha256"])
            features.append(
                np.asarray(
                    image.resize(
                        (thumbnail_size, thumbnail_size), Image.Resampling.BOX
                    ),
                    dtype=np.float32,
                ).reshape(-1)
                / 255
            )
            groups.append(row.get("video_id") or row.get("patient_id") or row["path"])
            if (index + 1) % 1000 == 0:
                print(f"Descriptors {label}: {index + 1}/{len(candidates)}", flush=True)
        ids = diverse_indices(features, groups, limit, minimum_distance)
        chosen = [candidates[i] for i in ids]
        selected.update(r["path"] for r in chosen)
        previews[label] = chosen
        reports.append(
            {
                "label": label,
                "available": len(candidates),
                "selected": len(chosen),
                "cap": limit,
                "videos": len(set(groups)),
            }
        )
        print(f"Selected {label}: {len(chosen)}/{len(candidates)}", flush=True)
    return [r["path"] for r in rows if r["path"] in selected], reports, previews


def write_selection_gallery(previews, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for index, (label, rows) in enumerate(previews.items()):
        # Spread displayed examples over the selection order, rather than just its first video round.
        ids = np.linspace(0, len(rows) - 1, min(64, len(rows)), dtype=int)
        canvas = Image.new("RGB", (8 * 128, ((len(ids) + 7) // 8) * 128))
        for tile, i in enumerate(ids):
            image = load_rgb(rows[i]["path"])
            image.thumbnail((128, 128))
            canvas.paste(image, ((tile % 8) * 128, (tile // 8) * 128))
        canvas.save(output / f"{index:02d}.jpg", quality=90)
