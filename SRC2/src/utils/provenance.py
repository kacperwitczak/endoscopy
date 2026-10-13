"""Code, model and data fingerprints used by strict experiment resume."""

import hashlib
import platform
import subprocess

import torch

from src.models.upstream import activate
from src.utils.config import PROJECT_ROOT, digest


def source_snapshot(root):
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8")
        for folder in ("src", "scripts")
        for p in sorted((root / folder).rglob("*"))
        if p.is_file() and p.suffix in {".py", ".yaml", ".yml"}
    }


def snapshot_environment(config, splits):
    import importlib.metadata

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    source = source_snapshot(PROJECT_ROOT)
    encoder_hash = (
        hashlib.sha256(
            (PROJECT_ROOT / config["feature_encoder"]).read_bytes()
        ).hexdigest()
        if config.get("feature_encoder")
        else None
    )
    generator_encoder = None
    if config.get("generator"):
        from src.models.generators.factory import validate_generator_spec

        spec = validate_generator_spec(config["generator"])
        with (PROJECT_ROOT / spec["weights"]).open("rb") as stream:
            weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if spec.get("weights_sha256") and weights_hash != spec["weights_sha256"]:
            raise ValueError("GastroNet generator weights changed")
        from src.utils.config import load_settings

        generator_encoder = {
            "weights_sha256": weights_hash,
            "source_commit": load_settings(PROJECT_ROOT / "dinov2_source.lock.yaml")[
                "commit"
            ],
            "source_lock_sha256": hashlib.sha256(
                (PROJECT_ROOT / "dinov2_source.lock.yaml").read_bytes()
            ).hexdigest(),
        }
        if spec["type"] == "gastronet_rae":
            from src.utils.files import file_hash

            generator_encoder["rae_lock_sha256"] = file_hash(
                PROJECT_ROOT / spec.get("assets_lock", "rae_models.lock.yaml")
            )
            if spec.get("decoder_checkpoint"):
                generator_encoder["decoder_checkpoint_sha256"] = file_hash(
                    PROJECT_ROOT / spec["decoder_checkpoint"]
                )
    return {
        "commit": commit,
        "dirty": dirty,
        "source_digest": digest(source),
        "source_snapshot": source,
        "feature_encoder_sha256": encoder_hash,
        "generator_encoder": generator_encoder,
        "split_digest": digest(splits),
        "config_digest": digest(config),
        "python": platform.python_version(),
        "packages": {
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "upstream_commit": activate(config["model"]),
    }
