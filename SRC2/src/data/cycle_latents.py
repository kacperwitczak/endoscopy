"""Immutable, disk-streamed GastroNet latent views for unpaired CycleDiff."""

import json
import random
from collections import Counter
from dataclasses import asdict

import numpy as np
import torch

from src.data.latent_cache_writer import LatentWriter, read_row, recoverable_rows
from src.data.preprocessing import PreprocessConfig, load_rgb, normalize, preprocess
from src.data.reconstruction_cache import ReconstructionCache, cache_directory
from src.data.splits import validate_splits
from src.data.training_selection import apply_train_selection
from src.utils.config import PROJECT_ROOT, digest, write_json
from src.utils.files import file_hash


def selected_records(config):
    source = json.loads((PROJECT_ROOT / config["splits"]).read_text(encoding="utf-8"))
    validate_splits(source["splits"])
    selected = {
        name: list(source["splits"][name]) for name in ("train", "validation", "test")
    }
    selected["train"], _ = apply_train_selection(selected["train"], config)
    excluded = set(config.get("exclude_endo_classes", []))
    selected = {
        name: sorted(
            [
                row
                for row in rows
                if not (row["domain"] == "ENDO" and row.get("label") in excluded)
            ],
            key=lambda r: r["path"],
        )
        for name, rows in selected.items()
    }
    for rows in selected.values():
        if {r["domain"] for r in rows} != {"CE", "ENDO"}:
            raise ValueError("Each CycleDiff split must contain both domains")
    return selected, source.get("policy")


def encoding_contract(config, records):
    spec = config["generator"]
    return {
        "records_digest": digest(records),
        "preprocessing": asdict(PreprocessConfig(**config["preprocessing"])),
        "encoder": {
            key: spec[key]
            for key in (
                "weights_sha256",
                "encoder_size",
                "input_resize",
                "layers",
                "affine_free_norm",
            )
        },
        "dinov2_lock": file_hash(PROJECT_ROOT / "dinov2_source.lock.yaml"),
        "encoding_code": file_hash(
            PROJECT_ROOT / "src/models/generators/gastronet_rae.py"
        ),
        "preprocessing_code": file_hash(PROJECT_ROOT / "src/data/preprocessing.py"),
        "views": {"train": [0, 1, 2, 3], "validation": [0], "test": [0]},
        "shape": [768, 16, 16],
        "dtype": "float16",
    }


def oriented(x, orientation):
    if orientation not in (0, 1, 2, 3):
        raise ValueError("Unknown latent orientation")
    if orientation & 1:
        x = x.flip(-1)
    if orientation & 2:
        x = x.flip(-2)
    return x


class LatentCache:
    def __init__(self, config):
        self.directory = cache_directory(config["latent_cache"])
        path = self.directory / "manifest.json"
        if not path.exists():
            raise FileNotFoundError(
                "Prepare latent cache once: prepare_data.py --action cycle_latents --config <yaml>"
            )
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        self.records, _ = selected_records(config)
        if self.manifest.get("format") != "cycle_latents_v1" or self.manifest.get(
            "contract"
        ) != encoding_contract(config, self.records):
            raise ValueError(
                "Cycle latent cache differs from source records/encoder/code/preprocessing"
            )
        if self.manifest.get("splits") != self.records:
            raise ValueError("Latent cache row order differs from its source contract")
        self.arrays = {}
        try:
            for split, rows in self.records.items():
                array = np.load(
                    self.directory / f"{split}.npy", mmap_mode="r", allow_pickle=False
                )
                self.arrays[split] = array
                expected = (len(rows), 4 if split == "train" else 1, 768, 16, 16)
                if (
                    array.shape != expected
                    or array.dtype != np.float16
                    or array.filename is None
                ):
                    raise ValueError("Latent cache header differs")
                if (
                    self.directory / f"{split}.npy"
                ).stat().st_size != array.offset + array.nbytes:
                    raise ValueError(
                        "Latent cache file is truncated or has trailing data"
                    )
        except BaseException:
            self.close()
            raise
        self.provenance = {
            "manifest_sha256": file_hash(path),
            "contract": self.manifest["contract"],
        }
        self.domains = {
            split: {
                domain: [i for i, r in enumerate(rows) if r["domain"] == domain]
                for domain in ("CE", "ENDO")
            }
            for split, rows in self.records.items()
        }

    def close(self):
        for array in self.arrays.values():
            array._mmap.close()
        self.arrays = {}

    def tensor(self, split, indices, orientations=None):
        if orientations is None:
            orientations = [0] * len(indices)
        if len(indices) != len(orientations) or (
            split != "train" and any(orientations)
        ):
            raise ValueError("Held-out cache has no augmented views")
        result = np.stack(
            [self.arrays[split][i, v] for i, v in zip(indices, orientations)]
        )
        if not np.isfinite(result).all():
            raise FloatingPointError("Invalid cached latent")
        return torch.from_numpy(result.astype(np.float32))

    def training_batch(self, seed, step, microbatch, count):
        # Stateless selection makes resume independent of DataLoader prefetch.
        output = []
        for domain in ("CE", "ENDO"):
            rng = random.Random(f"{seed}:{step}:{microbatch}:{domain}")
            indices = [rng.choice(self.domains["train"][domain]) for _ in range(count)]
            views = [rng.randrange(4) for _ in indices]
            output.append(self.tensor("train", indices, views))
        return tuple(output)


def freeze_foundation(config, device):
    from src.models.generators.gastronet_rae import create_gastronet_rae

    return (
        create_gastronet_rae(config["generator"], device).eval().requires_grad_(False)
    )


def _encode_views(foundation, rgb, index, views, config):
    x = torch.from_numpy(
        np.array(rgb.image(index), dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1
    )
    inputs = torch.stack([oriented(x, v) for v in range(views)])
    encoded = []
    for start in range(0, views, config["cache_batch_size"]):
        batch = inputs[start : start + config["cache_batch_size"]].to(config["device"])
        with torch.no_grad():
            z = foundation.encode(batch)
        if z.shape[1:] != (768, 16, 16) or not bool(torch.isfinite(z).all()):
            raise ValueError("Encoder returned invalid latents")
        encoded.append(z.cpu().to(torch.float16).numpy())
    return np.concatenate(encoded)


def prepare_latents(config, recover_partial=False):
    from src.utils.cycle_config import validate_cycle_config

    validate_cycle_config(config)
    from src.utils.seed import seed_everything

    seed_everything(config["seed"])
    records, policy = selected_records(config)
    directory = cache_directory(config["latent_cache"])
    if (directory / "manifest.json").exists():
        cache = LatentCache(config)
        try:
            return cache.provenance
        finally:
            cache.close()
    directory.mkdir(parents=True, exist_ok=True)
    contract = encoding_contract(config, records)
    progress_path = directory / "build_progress.json"
    legacy = not progress_path.exists() and any(directory.iterdir())
    if legacy and not recover_partial:
        raise FileExistsError(
            "Legacy incomplete cache exists. Use --recover-partial to scan it and "
            "verify anchor images against the encoder before adopting any rows."
        )
    progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {"format": "cycle_latents_build_v1", "contract": contract, "rows": {}}
    )
    if (
        progress.get("format") != "cycle_latents_build_v1"
        or progress.get("contract") != contract
    ):
        raise ValueError(
            "Partial latent cache belongs to different records/encoder/preprocessing"
        )
    foundation = freeze_foundation(config, config["device"])
    # Only E is needed here. Release ViTXL rather than retaining ~1.6 GB in RAM.
    foundation.decoder.cpu()
    foundation.decoder = torch.nn.Identity()
    prep = PreprocessConfig(**config["preprocessing"])
    all_rows = [r for rows in records.values() for r in rows]
    rgb = ReconstructionCache(config["rgb_cache"], all_rows, prep)
    lookup = {row["path"]: i for i, row in enumerate(all_rows)}
    try:
        for split, rows in records.items():
            views = 4 if split == "train" else 1
            shape = (len(rows), views, 768, 16, 16)
            partial = directory / f"{split}.partial.npy"
            final = directory / f"{split}.npy"
            completed = progress["rows"].get(split, 0)
            if legacy and (partial.exists() or final.exists()):
                existing = final if final.exists() else partial
                print(
                    f"Checking legacy {split} cache in small blocks; no encoding yet",
                    flush=True,
                )
                completed = recoverable_rows(existing, shape)
                if final.exists() and completed != len(rows):
                    raise ValueError("Legacy finalized split contains incomplete data")
                # Old files have no provenance. Check actual encoded anchors as
                # well as header/content; never infer validity from file size.
                for index in (
                    sorted({0, completed // 2, completed - 1}) if completed else []
                ):
                    expected = _encode_views(
                        foundation, rgb, lookup[rows[index]["path"]], views, config
                    )
                    if not np.allclose(
                        read_row(existing, shape, index),
                        expected,
                        rtol=0.003,
                        atol=0.003,
                    ):
                        raise ValueError(
                            "Legacy cache anchor differs from current encoder/records; leaving it untouched"
                        )
                progress["rows"][split] = completed
                write_json(progress_path, progress)
                print(
                    f"Recovered {split}: {completed}/{len(rows)} rows (anchor checks passed)",
                    flush=True,
                )
            if final.exists():
                if partial.exists() or completed != len(rows):
                    raise ValueError(
                        "Finalized cache split disagrees with saved progress"
                    )
                probe = np.load(final, mmap_mode="r", allow_pickle=False)
                try:
                    if (
                        probe.shape != shape
                        or probe.dtype != np.float16
                        or final.stat().st_size != probe.offset + probe.nbytes
                    ):
                        raise ValueError("Finalized cache split header or size differs")
                finally:
                    probe._mmap.close()
                print(f"Reusing completed {split}: {completed}/{len(rows)}", flush=True)
                continue
            if not progress_path.exists():
                write_json(progress_path, progress)
            writer = LatentWriter(partial, shape, completed)
            try:
                for i in range(completed, len(rows)):
                    writer.append(
                        _encode_views(
                            foundation, rgb, lookup[rows[i]["path"]], views, config
                        )
                    )
                    # At most 32 train rows (~48 MiB) await an explicit sync.
                    # Progress is durable BEFORE it is announced as complete.
                    if writer.completed % 32 == 0 or writer.completed == len(rows):
                        writer.sync()
                        progress["rows"][split] = writer.completed
                        write_json(progress_path, progress)
                        print(
                            f"Cycle cache {split}: {writer.completed}/{len(rows)} (saved)",
                            flush=True,
                        )
                writer.finish()
            finally:
                writer.close()
            partial.replace(final)
    finally:
        rgb.close()
        del foundation
    write_json(
        directory / "manifest.json",
        {
            "format": "cycle_latents_v1",
            "contract": encoding_contract(config, records),
            "splits": records,
            "policy": policy,
            "counts": {
                s: dict(Counter(r["domain"] for r in rows))
                for s, rows in records.items()
            },
            "clinical_validity_verified": False,
        },
    )
    cache = LatentCache(config)
    try:
        return cache.provenance
    finally:
        cache.close()


def original_tensor(row, config):
    image, geometry = preprocess(
        load_rgb(row["path"]),
        PreprocessConfig(**config["preprocessing"]),
        training=False,
    )
    return torch.from_numpy(normalize(image)), geometry
