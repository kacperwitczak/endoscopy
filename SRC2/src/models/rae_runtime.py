"""Validate and activate the pinned official RAE source and isolated dependencies."""

from pathlib import Path

from src.utils.config import PROJECT_ROOT
from src.utils.dependencies import prepend_import_path, verify_repository
from src.utils.files import file_hash


def verify_assets(lock):
    repo = PROJECT_ROOT / lock["source"]["directory"]
    verify_repository(repo, lock["source"]["commit"])
    for asset in lock["assets"]:
        path = PROJECT_ROOT / asset["destination"]
        if (
            not path.is_file()
            or path.stat().st_size != asset["bytes"]
            or file_hash(path) != asset["sha256"]
        ):
            raise ValueError(
                f"RAE asset missing or changed: {path}. Run python scripts/setup.py --component rae"
            )
    return repo


def activate_rae_runtime(lock):
    """Idempotent import of pinned author code in an isolated runtime."""
    repo = verify_assets(lock)
    runtime = PROJECT_ROOT / lock["runtime"]["directory"]
    prepend_import_path(runtime)
    import importlib.metadata

    import transformers

    if not Path(transformers.__file__).resolve().is_relative_to(runtime.resolve()):
        raise RuntimeError(
            "Run a fresh Python process with python scripts/setup.py --component rae dependencies"
        )
    for name, version in lock["runtime"]["packages"].items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"Isolated RAE dependency differs from lock: {name}")
    prepend_import_path(repo / "src")
    stage1 = importlib.import_module("stage1")
    if not Path(stage1.__file__).resolve().is_relative_to(repo.resolve()):
        raise RuntimeError("Another stage1 package shadows the pinned official RAE")
    return repo
