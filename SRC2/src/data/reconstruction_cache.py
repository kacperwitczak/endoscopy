"""Immutable, disk-backed uint8 RGB cache; no image hashes or resizing per fetch."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone

import numpy as np

from src.data.preprocessing import load_rgb, preprocess
from src.utils.config import PROJECT_ROOT, digest, write_json
from src.utils.files import file_hash


def cache_settings(prep):
    if prep.geometry != "pad" or prep.max_crop_fraction:
        raise ValueError(
            "RGB cache requires full-frame pad geometry without random crop"
        )
    # Random flip belongs to the loader, never to the immutable cache.
    return asdict(replace(prep, horizontal_flip=False))


def cache_directory(path):
    directory = (PROJECT_ROOT / path).resolve()
    if not directory.is_relative_to((PROJECT_ROOT / "data/cache").resolve()):
        raise ValueError("Reconstruction cache must stay in SRC2/data/cache")
    return directory


class ReconstructionCache:
    def __init__(self, path, records, prep):
        self.directory = cache_directory(path)
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                "Prepare the RGB cache once with prepare_data.py --action preprocess --config <experiment.yaml>"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != "reconstruction_rgb_uint8_v1" or manifest.get(
            "preprocessing"
        ) != cache_settings(prep):
            raise ValueError("RGB cache preprocessing differs from experiment")
        if manifest.get("preprocessing_code") != file_hash(
            preprocess.__code__.co_filename
        ):
            raise ValueError(
                "RGB cache preprocessing code differs; prepare a new cache"
            )
        mapping = {path: i for i, path in enumerate(manifest["paths"])}
        if len(mapping) != len(manifest["paths"]):
            raise ValueError("RGB cache contains duplicate source paths")
        if any(row["path"] not in mapping for row in records):
            raise ValueError("RGB cache does not cover requested records")
        # Includes original audited file/pixel hashes; no source image reads here.
        fingerprints = manifest["records"]
        if any(fingerprints[mapping[row["path"]]] != digest(row) for row in records):
            raise ValueError("RGB cache source records differ from dataset manifest")
        self.indices = [mapping[row["path"]] for row in records]
        self.size = prep.size
        self.shape = (len(mapping), prep.size, prep.size, 3)
        self.array_path = self.directory / "images.npy"
        self._array = np.load(self.array_path, mmap_mode="r", allow_pickle=False)
        if self._array.shape != self.shape or self._array.dtype != np.uint8:
            raise ValueError("RGB cache array shape or dtype differs")
        if self.array_path.stat().st_size != self._array.offset + self._array.nbytes:
            raise ValueError("RGB cache file size differs")
        self.provenance = {
            "manifest": str(manifest_path),
            "sha256": file_hash(manifest_path),
        }

    def __getstate__(self):
        # Windows spawned workers open their own map, rather than pickling its data.
        return {**self.__dict__, "_array": None}

    def close(self):
        if self._array is not None:
            self._array._mmap.close()
            self._array = None

    def image(self, index):
        if self._array is None:
            self._array = np.load(self.array_path, mmap_mode="r", allow_pickle=False)
            if self._array.shape != self.shape or self._array.dtype != np.uint8:
                raise ValueError("RGB cache array shape or dtype differs")
        return self._array[self.indices[index]]


def prepare_cache(path, records, prep, workers=4):
    settings = cache_settings(prep)
    directory = cache_directory(path)
    rows = sorted(
        {row["path"]: row for row in records}.values(), key=lambda row: row["path"]
    )
    if (directory / "manifest.json").exists():
        cache = ReconstructionCache(path, rows, prep)
        print(f"Reusing RGB cache: {len(rows)} images; no preprocessing", flush=True)
        return cache.provenance
    directory.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite a prior incomplete build or any existing data.
    partial = directory / "images.partial.npy"
    if partial.exists() or (directory / "images.npy").exists():
        raise FileExistsError("Incomplete cache exists; choose a new cache directory")
    partial.touch(exist_ok=False)
    array = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.uint8, shape=(len(rows), prep.size, prep.size, 3)
    )

    def convert(row):
        image, _ = preprocess(load_rgb(row["path"]), prep, training=False)
        return np.asarray(image, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bounded batches prevent retaining an entire dataset in RAM.
        for start in range(0, len(rows), 128):
            end = min(start + 128, len(rows))
            for index, rgb in enumerate(pool.map(convert, rows[start:end]), start):
                array[index] = rgb
            print(f"RGB cache: {end}/{len(rows)}", flush=True)
    array.flush()
    del array
    partial.replace(directory / "images.npy")
    write_json(
        directory / "manifest.json",
        {
            "format": "reconstruction_rgb_uint8_v1",
            "preprocessing": settings,
            "preprocessing_code": file_hash(preprocess.__code__.co_filename),
            "paths": [row["path"] for row in rows],
            "records": [digest(row) for row in rows],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return ReconstructionCache(path, rows, prep).provenance
