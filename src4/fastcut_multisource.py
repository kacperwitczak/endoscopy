"""Use the June unpaired FastCUT trainer with all local Capsule Vision sources."""

import argparse
import csv
import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .paths import REPO, SRC4, output_path, sha256

sys.path.insert(0, str(REPO / "src"))
from endo_cut_translate import train as legacy
from endo_cut_translate.config import ExperimentConfig
from endo_translate.data import EndoscopyImageFolder, UnpairedEndoscopyDataset


CV2024 = SRC4 / "data/capsule_vision_2024/Dataset"
AIIMS = SRC4 / "data/aiims_cv2024"
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def prepare(directory):
    partitions = [("aiims_official_test", AIIMS), ("training", CV2024 / "training"),
                  ("validation", CV2024 / "validation")]
    original, retained = Counter(), Counter()
    seen = set()
    manifest = directory / "source_frames.csv"
    with manifest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "partition", "source", "sha256"))
        writer.writeheader()
        for partition, root in partitions:
            if not root.is_dir():
                raise FileNotFoundError(root)
            for path in sorted(root.rglob("*")):
                if path.suffix.lower() not in SUFFIXES or not path.is_file():
                    continue
                source = "AIIMS" if partition == "aiims_official_test" else path.parent.name
                original[partition] += 1
                digest = sha256(path)
                if digest in seen:
                    continue
                seen.add(digest)
                retained[source] += 1
                writer.writerow(dict(path=str(path), partition=partition, source=source, sha256=digest))
    summary = {"original_by_partition": dict(original), "retained_by_source": dict(retained),
               "duplicates_removed": sum(original.values()) - len(seen), "retained": len(seen),
               "manifest_sha256": sha256(manifest), "includes_official_aiims_test": True,
               "synthetic_degradation": False}
    (directory / "source_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


class ManifestFrames(EndoscopyImageFolder):
    def __init__(self, cfg, paths):
        self.cfg = cfg
        self.paths = paths
        self.training = True


class MultiSourcePairs(UnpairedEndoscopyDataset):
    def __init__(self, cfg, paths, target_paths=None):
        self.source = ManifestFrames(cfg, paths)
        if target_paths is None:
            self.target = EndoscopyImageFolder(cfg.classical_root, cfg, exclude_classes=cfg.target_exclude_classes)
        else:
            self.target = ManifestFrames(cfg, target_paths)
        self.training = True


class TimedBatches:
    def __init__(self, loader):
        self.loader = loader
        self.elapsed = None

    def __len__(self):
        return 12

    def __iter__(self):
        iterator = iter(self.loader)
        for index in range(len(self)):
            if index == 4:
                torch.cuda.synchronize()
                self.start = perf_counter()
            yield next(iterator)
        torch.cuda.synchronize()
        self.elapsed = perf_counter() - self.start


def apply_telea_paths(dataset, map_path, *, root=None):
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    if root is not None and mapping["root"] != str(root):
        raise ValueError("Telea mapping was prepared for another HyperKvasir root")
    if root is None and not mapping.get("capsule_manifest"):
        raise ValueError("Expected a mapping prepared from a capsule manifest")
    count = 0
    image_root = map_path.resolve().parent / "images"
    for index, path in enumerate(dataset.paths):
        replacement = mapping["entries"].get(str(path.resolve()))
        if replacement is not None:
            cleaned = Path(replacement["image"]).resolve()
            if not cleaned.is_relative_to(image_root) or not cleaned.is_file():
                raise ValueError(f"Missing Telea copy: {cleaned}")
            dataset.paths[index] = cleaned
            count += 1
    return count


def train(directory, batch, *, profile=False, source_manifest=None, target_manifest=None,
          epochs=1, resume=None, capsule_target=False, hyperkvasir=None, cv2024=CV2024,
          target_telea_map=None, source_telea_map=None):
    source_manifest = (source_manifest or directory / "source_frames.csv").resolve()
    with source_manifest.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    paths = [Path(row["path"]) for row in records]
    if not paths:
        raise ValueError("The Capsule Vision source manifest is empty")
    cfg = ExperimentConfig()
    cfg.data.capsule_root = cv2024.resolve()
    if hyperkvasir is not None:
        cfg.data.classical_root = hyperkvasir.resolve()
    cfg.data.batch_size = batch
    cfg.train.epochs = epochs
    cfg.train.resume = resume
    cfg.train.output_dir = directory / ("batch_probes" if profile else "runs")
    cfg.train.sample_items = 8
    cfg.train.sample_every = 100
    cfg.train.log_every = 50
    target_paths = None
    if target_manifest is not None:
        target_manifest = target_manifest.resolve()
        with target_manifest.open(encoding="utf-8", newline="") as stream:
            target_paths = [Path(row["image"]).resolve() for row in csv.DictReader(stream)]
        if not target_paths or len(set(target_paths)) != len(target_paths):
            raise ValueError("The target manifest must list unique images")
        target_root = cfg.data.capsule_root if capsule_target else cfg.data.classical_root
        for path in target_paths:
            if not path.is_relative_to(target_root) or not path.is_file():
                raise ValueError(f"Expected a target image under {target_root}: {path}")
    elif capsule_target:
        raise ValueError("A capsule target needs an explicit target manifest")
    pairs = MultiSourcePairs(cfg.data, paths, target_paths)
    source_telea_count = target_telea_count = 0
    if source_telea_map is not None:
        source_telea_count = apply_telea_paths(pairs.source, source_telea_map)
        print(f"Telea applied to {source_telea_count}/{len(pairs.source)} source frames", flush=True)
    if target_telea_map is not None:
        target_telea_count = apply_telea_paths(
            pairs.target, target_telea_map, root=None if capsule_target else cfg.data.classical_root)
        print(f"Telea applied to {target_telea_count}/{len(pairs.target)} target frames", flush=True)
    start_epoch = 0
    loader_generator = None
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        start_epoch = state["epoch"]
        if not 0 < start_epoch < epochs or state["config"]["data"]["batch_size"] != batch:
            raise ValueError("Resume requires an earlier checkpoint and the same batch size")
        loader_generator = torch.Generator().manual_seed(cfg.train.seed + start_epoch)
        print(f"Resuming from epoch {start_epoch}, step {state['step']} at {resume}", flush=True)
        del state
    if not profile:
        metadata = {"source_manifest": str(source_manifest), "source_manifest_sha256": sha256(source_manifest),
                    "source_frames": len(paths), "target_frames": len(pairs.target), "batch_size": batch,
                    "target_domain": "capsule" if capsule_target else "hyperkvasir",
                    "target_telea_frames": target_telea_count, "source_telea_frames": source_telea_count,
                    "source_counts": dict(Counter(row.get("source") or "unknown" for row in records)),
                    "start_epoch": start_epoch, "total_epochs": epochs,
                    "includes_official_aiims_test": any(
                        row.get("partition") == "aiims_official_test" for row in records
                    ), "synthetic_degradation": False}
        if target_manifest is not None:
            metadata.update(target_manifest=str(target_manifest), target_manifest_sha256=sha256(target_manifest))
        if target_telea_map is not None:
            metadata.update(target_telea_map=str(target_telea_map), target_telea_sha256=sha256(target_telea_map))
        if source_telea_map is not None:
            metadata.update(source_telea_map=str(source_telea_map), source_telea_sha256=sha256(source_telea_map))
        if resume is not None:
            metadata.update(resume=str(resume), resume_sha256=sha256(resume))
        (directory / "training_inputs.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if profile:
        cfg.train.checkpoint_every = 2
        torch.cuda.reset_peak_memory_stats()
    print(f"FastCUT: {len(pairs.source)} capsule source frames, {len(pairs.target)} target frames, "
          f"batch {batch}, epochs {start_epoch + 1}-{epochs}, profile={profile}", flush=True)
    loader = DataLoader(pairs, batch_size=batch, shuffle=True, num_workers=cfg.data.num_workers,
                        pin_memory=torch.cuda.is_available(), generator=loader_generator)
    batches = TimedBatches(loader) if profile else loader
    legacy.build_dataloader = lambda cfg, training: batches
    legacy.tqdm = partial(legacy.tqdm, file=sys.stdout, mininterval=2.0, ascii=True)
    legacy.train(cfg)
    if profile:
        item = {"batch": batch, "frames_per_second": round(8 * batch / batches.elapsed, 2),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        (directory / f"batch_{batch}.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
        print(item, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "profile", "train"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--target-manifest", type=Path)
    parser.add_argument("--target-telea-map", type=Path)
    parser.add_argument("--source-telea-map", type=Path)
    parser.add_argument("--capsule-target", action="store_true")
    parser.add_argument("--hyperkvasir", type=Path)
    parser.add_argument("--cv2024", type=Path, default=CV2024)
    parser.add_argument("--epochs", type=int, default=1, help="Total epoch limit, including resumed epochs")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error("--batch and --epochs must be positive")
    if args.action == "profile" and (args.epochs != 1 or args.resume is not None):
        parser.error("Use a single fresh epoch for profiling")
    torch.set_num_threads(4)
    directory = output_path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(directory)
    else:
        train(directory, args.batch, profile=args.action == "profile",
              source_manifest=args.source_manifest, target_manifest=args.target_manifest,
              epochs=args.epochs, resume=args.resume.resolve() if args.resume is not None else None,
              capsule_target=args.capsule_target, hyperkvasir=args.hyperkvasir, cv2024=args.cv2024,
              target_telea_map=args.target_telea_map, source_telea_map=args.source_telea_map)


if __name__ == "__main__":
    main()
