"""Prepare and use conservative Telea copies for SRC4 training pairs."""

import json
import tempfile
from dataclasses import asdict
from hashlib import sha256 as hash_bytes
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from benchamarks.shared.experiment import write_json
from benchamarks.shared.manifest import read_manifest

from .data import collect_pairs
from .paths import SRC4, output_path, sha256
from .telea import TeleaSettings, clean_rgb


def cache_contract(data, manifest_hash):
    recipe = sha256(SRC4 / "telea.py")
    settings = TeleaSettings()
    contract = {
        "format": "src4_telea_left_v1",
        "manifest_sha256": manifest_hash,
        "recipe_sha256": recipe,
        "settings": asdict(settings),
        "opencv": cv2.__version__,
        "excluded_classes": list(data["exclude_classes"]),
    }
    fingerprint = hash_bytes(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    directory = Path(data["telea_cache"]) / fingerprint[:24]
    return directory, contract, settings


def source_signature(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def load_cache(directory, contract):
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Telea cache missing: {path}. Run python -B -m src4 prepare-telea with this manifest."
        )
    cache = json.loads(path.read_text(encoding="utf-8"))
    if cache.get("contract") != contract or not isinstance(cache.get("entries"), dict):
        raise ValueError(f"Invalid Telea cache: {path}")
    return cache


def existing_cache(data, manifest_hash):
    directory, contract, _ = cache_contract(data, manifest_hash)
    if data["exclude_classes"] and not (directory / "manifest.json").is_file():
        # A cache for the same manifest without exclusions also covers this subset.
        full_dir, full_contract, _ = cache_contract({**data, "exclude_classes": []}, manifest_hash)
        if (full_dir / "manifest.json").is_file():
            return full_dir, full_contract
    return directory, contract


def cleaned_pairs(rows_by_role, data, manifest_hash):
    directory, contract = existing_cache(data, manifest_hash)
    cache = load_cache(directory, contract)
    mapped = {}
    for role, rows in rows_by_role.items():
        mapped[role] = []
        for row in rows:
            source = Path(row["image"])
            entry = cache["entries"].get(row["sample_id"])
            if entry is None or entry["source_stat"] != source_signature(source):
                raise ValueError(f"Stale Telea cache for {source}. Prepare copies in a new data.telea_cache directory.")
            if entry["file"]:
                cleaned = directory / entry["file"]
                if not cleaned.is_file():
                    raise FileNotFoundError(f"Missing Telea copy: {cleaned}")
                row = {**row, "image": str(cleaned)}
            mapped[role].append(row)
    return mapped, sha256(directory / "manifest.json")


def prepare_telea(data):
    manifest = Path(data["manifest"])
    manifest_hash = sha256(manifest)
    directory, contract, settings = cache_contract(data, manifest_hash)
    directory = output_path(directory)
    # Cover the full validation pool so the same copies support different preview budgets.
    rows_by_role = collect_pairs(
        read_manifest(manifest), {**data, "validation_images": 0}, data["seed"]
    )
    cached_directory, cached_contract = existing_cache(data, manifest_hash)
    if directory.exists() or (cached_directory / "manifest.json").is_file():
        cleaned_pairs(rows_by_role, data, manifest_hash)
        cache = load_cache(cached_directory, cached_contract)
        summary = {
            role: {"frames": len(rows),
                   "repaired": sum(bool(cache["entries"][row["sample_id"]]["file"]) for row in rows)}
            for role, rows in rows_by_role.items()
        }
        print(f"Reusing Telea cache: {cached_directory}", flush=True)
        return cached_directory, summary

    directory.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    summary = {}
    entries = {}
    with tempfile.TemporaryDirectory(dir=directory.parent) as staging_dir:
        staging = Path(staging_dir)
        (staging / "images").mkdir()
        (staging / "masks").mkdir()
        for role, rows in rows_by_role.items():
            repaired_count = 0
            for index, row in enumerate(rows, 1):
                source = Path(row["image"])
                signature = source_signature(source)
                with Image.open(source) as handle:
                    original = np.asarray(handle.convert("RGB"))
                repaired, mask = clean_rgb(original, "ENDO", settings)
                entry = {"source": str(source), "source_stat": signature, "file": None}
                if mask.any():
                    if not np.array_equal(repaired[mask == 0], original[mask == 0]):
                        raise ValueError(f"Telea changed pixels outside the mask: {source}")
                    name = f"{role}_{index:06d}.png"
                    Image.fromarray(repaired).save(staging / "images" / name)
                    Image.fromarray(mask).save(staging / "masks" / name)
                    entry.update(file=f"images/{name}", mask=f"masks/{name}")
                    repaired_count += 1
                if source_signature(source) != signature:
                    raise ValueError(f"Source changed during Telea preparation: {source}")
                entries[row["sample_id"]] = entry
                if index % 500 == 0 or index == len(rows):
                    print(f"Telea {role}: {index}/{len(rows)}, repaired {repaired_count}", flush=True)
            summary[role] = {"frames": len(rows), "repaired": repaired_count}
        write_json(staging / "manifest.json", {
            "contract": contract, "summary": summary, "entries": entries,
        })
        staging.rename(directory)
    return directory, summary
