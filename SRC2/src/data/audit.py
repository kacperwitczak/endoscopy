"""Decode every image, inventory metadata and duplicates without modifying sources."""

import csv
import hashlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.utils.files import file_hash

from .preprocessing import field_bbox

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
CE_PATHOLOGY = {
    "Angiectasia",
    "Blood - fresh",
    "Blood - hematin",
    "Erosion",
    "Erythema",
    "Lymphangiectasia",
    "Polyp",
    "Ulcer",
}


def scan(config):
    records = []
    for domain, definition in config["domains"].items():
        root = Path(definition["root"])
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            label = path.parent.name
            parts = path.relative_to(root).parts
            video_id, status, anatomy = None, "unknown", "unknown"
            if definition["kind"] == "capsule":
                match = re.fullmatch(r"([0-9a-f]{16})_(\d+)", path.stem)
                video_id = match.group(1) if match else None
                if label == "Normal clean mucosa":
                    status = "normal_mucosa"
                elif label in CE_PATHOLOGY:
                    status = "pathological_finding"
                else:
                    status = "landmark_or_other"
                anatomy = {
                    "Pylorus": "pylorus",
                    "Ileocecal valve": "ileocecal-valve",
                    "Ampulla of vater": "ampulla-of-vater",
                }.get(label, "unspecified-capsule-location")
            elif definition["kind"] == "hyperkvasir":
                anatomy = parts[0] if len(parts) > 2 else "unknown"
                status = (
                    "pathological_finding"
                    if "pathological-findings" in parts
                    else "landmark_quality_or_intervention"
                )
            else:
                raise ValueError(f"Unknown dataset kind: {definition['kind']}")
            records.append(
                {
                    "path": str(path.resolve()),
                    "relative_path": path.relative_to(root).as_posix(),
                    "domain": domain,
                    "label": label,
                    "anatomy": anatomy,
                    "finding_status": status,
                    "patient_id": None,
                    "video_id": video_id,
                    "mask_path": None,
                    "group_id_source": "filename_video_prefix"
                    if video_id
                    else "unavailable",
                }
            )
    if not records:
        raise ValueError("No source images found")
    metadata_path = config.get("metadata_csv")
    if metadata_path:
        with open(metadata_path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        metadata = {}
        for row in rows:
            key = (row["domain"], row["relative_path"].replace("\\", "/"))
            if key in metadata:
                raise ValueError(f"Duplicate metadata row: {key}")
            metadata[key] = row
        known = {(r["domain"], r["relative_path"]) for r in records}
        if set(metadata) - known:
            raise ValueError("Metadata contains unknown image paths")
        for record in records:
            row = metadata.get((record["domain"], record["relative_path"]))
            if row:
                for key in (
                    "patient_id",
                    "video_id",
                    "anatomy",
                    "finding_status",
                    "mask_path",
                ):
                    if row.get(key):
                        record[key] = row[key]
                if record["mask_path"]:
                    record["mask_path"] = str(
                        (Path(metadata_path).parent / record["mask_path"]).resolve()
                    )
                    if not Path(record["mask_path"]).is_file():
                        raise ValueError(
                            f"Missing segmentation mask: {record['mask_path']}"
                        )
                record["group_id_source"] = "metadata_csv"
    return records


def inspect_record(record):
    record = dict(record)
    path = Path(record["path"])
    try:
        record.update(extension=path.suffix.lower(), file_bytes=path.stat().st_size)
        record["file_sha256"] = file_hash(path)
        with Image.open(path) as image:
            image.load()  # Full decode; header-only checks do not detect truncated data.
            rgb = image.convert("RGB")
            record.update(
                width=image.width,
                height=image.height,
                aspect_ratio=round(image.width / image.height, 6),
                mode=image.mode,
                channels=len(image.getbands()),
                format=image.format,
                icc_profile_present=bool(image.info.get("icc_profile")),
                pixel_sha256=hashlib.sha256(
                    str(rgb.size).encode() + rgb.tobytes()
                ).hexdigest(),
            )
            small = np.asarray(rgb.resize((96, 96)), dtype=np.float32)
            gray = small.mean(axis=2)
            black = small.max(axis=2) <= 12
            corner = np.concatenate(
                [
                    black[:10, :10].ravel(),
                    black[:10, -10:].ravel(),
                    black[-10:, :10].ravel(),
                    black[-10:, -10:].ravel(),
                ]
            )
            record.update(
                black_fraction=float(black.mean()),
                black_corner_fraction=float(corner.mean()),
                proposed_field_bbox=field_bbox(rgb),
                mean_brightness=float(gray.mean()),
                gradient_energy=float(
                    (np.diff(gray, axis=0) ** 2).mean()
                    + (np.diff(gray, axis=1) ** 2).mean()
                ),
                error=None,
            )
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def audit(records, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = []
        for i, record in enumerate(pool.map(inspect_record, records)):
            result.append(record)
            if (i + 1) % 5000 == 0:
                print(f"Decoded {i + 1}/{len(records)}", flush=True)
    return result


def summarize(records):
    summaries = {}
    for domain in sorted({r["domain"] for r in records}):
        all_rows = [r for r in records if r["domain"] == domain]
        valid = [r for r in all_rows if not r["error"]]

        def counts(key):
            return dict(sorted(Counter(str(r[key]) for r in valid).items()))

        summaries[domain] = {
            "images": len(all_rows),
            "decodable": len(valid),
            "corrupt": [r["path"] for r in all_rows if r["error"]],
            "patients_known": len({r["patient_id"] for r in valid if r["patient_id"]}),
            "videos_known": len({r["video_id"] for r in valid if r["video_id"]}),
            "missing_group_ids": sum(
                not (r["patient_id"] or r["video_id"]) for r in valid
            ),
            "labels": counts("label"),
            "finding_status": counts("finding_status"),
            "anatomy": counts("anatomy"),
            "modes": counts("mode"),
            "channels": counts("channels"),
            "formats": counts("format"),
            "aspect_ratios": counts("aspect_ratio"),
            "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in valid)),
            "black_corner_candidates": sum(
                r["black_corner_fraction"] > 0.8 for r in valid
            ),
            "mean_brightness": float(np.mean([r["mean_brightness"] for r in valid]))
            if valid
            else None,
            "icc_profiles": sum(r["icc_profile_present"] for r in valid),
        }
    duplicates = Counter(r["pixel_sha256"] for r in records if not r["error"])
    return {
        "domains": summaries,
        "duplicate_pixel_groups": sum(n > 1 for n in duplicates.values()),
        "duplicate_extra_images": sum(n - 1 for n in duplicates.values()),
    }
