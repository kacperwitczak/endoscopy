"""Run frozen-expert CE-to-ENDO and training-transfer ENDO-to-CE benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import torch
import yaml
from PIL import Image
from torchvision.transforms.functional import to_tensor

from benchamarks.frozen_expert.benchmark import run as run_frozen
from benchamarks.shared.experiment import write_json
from benchamarks.shared.manifest import read_manifest
from benchamarks.shared.tasks import Task, read_image
from benchamarks.training_transfer.benchmark import run as run_training

from .data import seed_for
from .paths import SRC4, output_path, sha256

DEFAULT_CONFIG = SRC4 / "configs" / "benchmark.yaml"
DIRECTION = "capsule_to_classic"
PROTOCOLS = ("frozen", "training")


def _rgb(image: torch.Tensor):
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("Expected one RGB image with shape [1, 3, H, W]")
    return image[0].detach().permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy()


def _image_key(image: torch.Tensor) -> str:
    pixels = _rgb(image)
    digest = hashlib.sha256(str(pixels.shape).encode("ascii"))
    digest.update(pixels.tobytes())
    return digest.hexdigest()


def _fit_groups(groups, checkpoint_manifest, rows: list[dict[str, str]], manifest_hash: str) -> dict[str, list[str]]:
    if checkpoint_manifest != manifest_hash:
        raise ValueError("Restoration checkpoint was fitted using a different manifest")
    roles = {"translator_train", "translator_val"}
    if not isinstance(groups, dict) or groups.keys() != roles:
        raise ValueError("Restoration checkpoint must declare translator_train and translator_val groups")
    for role, used in groups.items():
        allowed = {row["group_id"] for row in rows if row["domain"] == "classic" and row["split"] == role}
        if (
            not isinstance(used, list)
            or not used
            or any(not isinstance(group, str) or group not in allowed for group in used)
        ):
            raise ValueError(f"Restoration checkpoint contains invalid classic {role} groups")
    return {role: sorted(set(used)) for role, used in sorted(groups.items())}


def _frozen_rows(task, rows, experts):
    if "classic" not in experts:
        task.select(rows, "classic", "expert_train")
        task.select(rows, "classic", "expert_val")
    return {row["sample_id"]: row for row in task.select(rows, "capsule", "test")}


def _training_transfer_config(task, rows, reverse_cache):
    for split in ("expert_train", "expert_val", "test"):
        task.select(rows, "capsule", split)
    donors = task.select(rows, "classic", "expert_train")
    config = {"targets": ["capsule"], "variants": ["native", "raw_mix"]}
    if reverse_cache is None:
        return config

    mapping = json.loads(reverse_cache.read_text(encoding="utf-8"))
    if mapping.get("direction") != "ENDO_TO_CE" or mapping.get("complete") is not True:
        raise ValueError("Training transfer requires a complete ENDO_TO_CE cache")
    records = {record["rgb_sha256"]: record["file"] for record in mapping["records"]}
    for row in donors:
        with Image.open(row["image"]) as image:
            key = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if key not in records or not (reverse_cache.parent / records[key]).is_file():
            raise ValueError(f"ENDO_TO_CE cache has no translation for {row['sample_id']}")
    config["variants"].append("translated_mix")
    config["translator"] = {
        "kind": "plugin",
        "factory": "benchamarks.training_transfer.adapters.cached:build_translator",
        "name": reverse_cache.parent.name,
        "options": {"mapping": str(reverse_cache), "checkpoint_sha256": mapping["checkpoint_sha256"]},
    }
    return config


@torch.inference_mode()
def _cache_restorations(restorer, rows, root: Path, device: torch.device, *, seed: int, steps: int | None):
    root.mkdir()
    records = {}
    for sample_id, row in sorted(rows.items()):
        image = read_image(row)
        key = _image_key(image)
        if key not in records:
            image_seed = seed_for(seed, key) % (2**63)
            result = restorer.restore(image.to(device), seed=image_seed, steps=steps)
            if result.shape != image.shape or not result.is_floating_point():
                raise ValueError(f"Restoration returned invalid RGB dimensions for {sample_id}")
            if not torch.isfinite(result).all() or result.min() < 0 or result.max() > 1:
                raise ValueError(f"Restoration produced invalid RGB values for {sample_id}")
            output = root / f"{key}.png"
            Image.fromarray(_rgb(result)).save(output)
            records[key] = {"sha256": sha256(output), "sample_ids": []}
        records[key]["sample_ids"].append(sample_id)
    return records


def build_translator(
    *, source: str, destination: str, reference, device: torch.device, config_dir: Path, options: dict,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Load a frozen CE → ENDO cache through the colleague's translator plugin API."""
    if (source, destination) != ("capsule", "classic"):
        raise ValueError("SRC4 restoration accepts only capsule-to-classic translation")
    mapping_path = config_dir / options["mapping"]
    mapping_bytes = mapping_path.read_bytes()
    if hashlib.sha256(mapping_bytes).hexdigest() != options["mapping_sha256"]:
        raise ValueError("Restoration cache mapping differs from the benchmark configuration")
    mapping = json.loads(mapping_bytes)
    for name in ("direction", "manifest_sha256", "checkpoint_sha256", "method"):
        if mapping[name] != options[name]:
            raise ValueError(f"Restoration cache mismatch: {name}")
    if mapping["direction"] != DIRECTION:
        raise ValueError("Restoration cache has an invalid direction")
    records = mapping["records"]

    def translate(image: torch.Tensor) -> torch.Tensor:
        key = _image_key(image)
        if key not in records:
            raise ValueError("Input frame has no cached SRC4 restoration")
        payload = (mapping_path.parent / f"{key}.png").read_bytes()
        if hashlib.sha256(payload).hexdigest() != records[key]["sha256"]:
            raise ValueError("Cached restoration image has changed")
        with Image.open(io.BytesIO(payload)) as restored:
            result = to_tensor(restored.convert("RGB")).unsqueeze(0).to(device)
        if result.shape != image.shape:
            raise ValueError("Cached restoration differs from the input image geometry")
        return result

    return translate


def _run_frozen(manifest, checkpoint, config, rows, device, output, seed, steps):
    from .inference import load_restorer

    selected = _frozen_rows(Task(config), rows, config.get("experts", {}))
    manifest_hash = sha256(manifest)
    restorer = load_restorer(checkpoint, device)
    groups = _fit_groups(restorer.fit_groups, restorer.manifest_sha256, rows, manifest_hash)
    method = restorer.method
    if method not in {"gan", "fastcut", "unet", "dit"}:
        raise ValueError(f"Unknown restoration method: {method}")
    run_dir = output / f"{method}-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    cache_root = run_dir / "cache"
    checkpoint_hash = sha256(checkpoint)
    print(f"Caching {len(selected)} capsule frames for {method}", flush=True)
    records = _cache_restorations(restorer, selected, cache_root, device, seed=seed, steps=steps)
    metadata = {
        "direction": DIRECTION,
        "method": method,
        "manifest_sha256": manifest_hash,
        "checkpoint_sha256": checkpoint_hash,
    }
    mapping_path = cache_root / "mapping.json"
    write_json(mapping_path, {
        **metadata,
        "checkpoint": str(checkpoint),
        "sampling_steps": restorer.sampling_steps if steps is None else steps,
        "seed": seed,
        "foundation_provenance": restorer.foundation_provenance,
        "records": records,
    })
    del restorer

    groups_path = run_dir / "fit_groups.json"
    write_json(groups_path, groups)
    plugin = {
        "kind": "plugin",
        "factory": "src4.benchmark:build_translator",
        "name": method,
        "fit_groups": {DIRECTION: str(groups_path)},
        "options": {**metadata, "mapping": str(mapping_path), "mapping_sha256": sha256(mapping_path)},
    }
    protocol_config = {**config, "targets": ["capsule"], "translator": plugin, "output_root": str(run_dir / "frozen")}
    saved_config = run_dir / "frozen.yaml"
    saved_config.write_text(yaml.safe_dump(protocol_config, sort_keys=False), encoding="utf-8")
    return run_frozen(saved_config) / "results.json"


def run(
    manifest: Path,
    checkpoint: Path | None = None,
    config_path: Path = DEFAULT_CONFIG,
    *,
    protocol: str = "both",
    output: Path = SRC4 / "outputs" / "benchmarks",
    reverse_cache: Path | None = None,
) -> dict[str, Path]:
    if protocol != "both" and protocol not in PROTOCOLS:
        raise ValueError(f"Unknown benchmark protocol: {protocol}")
    protocols = PROTOCOLS if protocol == "both" else (protocol,)
    if ("frozen" in protocols) != (checkpoint is not None):
        raise ValueError("--checkpoint is required only for frozen_expert (CE_TO_ENDO)")
    if reverse_cache is not None and "training" not in protocols:
        raise ValueError("--reverse-cache is used only by training_transfer (ENDO_TO_CE)")
    reverse_cache = reverse_cache.resolve() if reverse_cache is not None else None
    manifest, config_path = manifest.resolve(), config_path.resolve()
    output = output_path(output)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Benchmark configuration must be a mapping")
    seed = config.pop("restoration_seed", 42)
    steps = config.pop("sampling_steps", None)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError("restoration_seed must be an integer in [0, 2^63)")
    if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool) or steps < 1):
        raise ValueError("sampling_steps must be a positive integer or null")
    for spec in config.get("experts", {}).values():
        for field in ("checkpoint", "implementation_root"):
            if field in spec:
                spec[field] = str((config_path.parent / spec[field]).resolve())
    device = config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    config = {**config, "manifest": str(manifest), "device": str(device)}
    rows = read_manifest(manifest)
    transfer = None
    if "training" in protocols:
        transfer = _training_transfer_config(Task(config), rows, reverse_cache)

    report_paths = {}
    old_hub_dir = torch.hub.get_dir()
    torch.hub.set_dir(str(output_path(SRC4 / "outputs" / "torch_hub")))
    try:
        if checkpoint is not None:
            report_paths["frozen"] = _run_frozen(manifest, checkpoint.resolve(), config, rows, device, output, seed, steps)
        if transfer is not None:
            run_dir = output / f"transfer-{uuid4().hex[:12]}"
            run_dir.mkdir(parents=True)
            saved_config = run_dir / "training.yaml"
            protocol_config = {**config, **transfer, "output_root": str(run_dir)}
            saved_config.write_text(yaml.safe_dump(protocol_config, sort_keys=False), encoding="utf-8")
            print(f"Training transfer ENDO_TO_CE: {', '.join(transfer['variants'])}", flush=True)
            report_paths["training"] = run_training(saved_config) / "results.json"
    finally:
        torch.hub.set_dir(old_hub_dir)
    return report_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Shared grouped benchmark CSV")
    parser.add_argument("--checkpoint", type=Path, help="CE-to-ENDO checkpoint for frozen_expert")
    parser.add_argument("--reverse-cache", type=Path, help="Complete ENDO_TO_CE mapping.json for translated_mix")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Expert and sampling settings")
    parser.add_argument("--protocol", choices=("both", *PROTOCOLS), default="both")
    parser.add_argument("--output", type=Path, default=SRC4 / "outputs" / "benchmarks", help="Output directory inside src4")
    args = parser.parse_args()
    for name, report in run(
        args.manifest, args.checkpoint, args.config,
        protocol=args.protocol, output=args.output, reverse_cache=args.reverse_cache,
    ).items():
        print(f"{name}: {report}", flush=True)


if __name__ == "__main__":
    main()
