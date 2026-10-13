"""Explicit output ownership, uniform timestamped runs and resume metadata."""

from datetime import datetime, timezone
from pathlib import Path

from src.utils.config import PROJECT_ROOT, write_json, write_yaml


def output_directory(path, root=PROJECT_ROOT, require_empty=False):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Output directory must stay below {root}")
    if path.exists() and (not path.is_dir() or require_empty and any(path.iterdir())):
        raise ValueError("Output directory must be empty to avoid stale artifacts")
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_run(root, name, config, provenance, resume=None):
    """Check immutable metadata BEFORE writing anything into a resumed run."""
    root = Path(root).resolve()
    if not name or Path(name).name != name:
        raise ValueError("Run name must be a single path component")
    run = (
        Path(resume).resolve().parents[1]
        if resume
        else root
        / (name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    if not run.is_relative_to(root) or run == root:
        raise ValueError("Run directory is outside the configured output root")
    if resume:
        import json

        from src.utils.config import load_settings

        if (run / "config.yaml").exists() and load_settings(
            run / "config.yaml"
        ) != config:
            raise ValueError(
                "Existing run configuration differs; metadata was not overwritten"
            )
        if (run / "provenance.json").exists() and json.loads(
            (run / "provenance.json").read_text(encoding="utf-8")
        ) != provenance:
            raise ValueError(
                "Existing run provenance differs; metadata was not overwritten"
            )
    run.mkdir(parents=True, exist_ok=bool(resume))
    write_yaml(run / "config.yaml", config)
    write_json(run / "provenance.json", provenance)
    return run
