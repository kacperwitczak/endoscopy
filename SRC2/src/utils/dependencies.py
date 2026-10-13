"""Pinned upstream code and import-path contracts shared by model integrations."""

import subprocess
import sys
from pathlib import Path


def verify_repository(root, expected_commit, allow_bytecode=True):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Pinned repository missing: {root}")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    dirty = [
        line
        for line in status.splitlines()
        if not (
            allow_bytecode
            and line.startswith("?? ")
            and "__pycache__" in Path(line[3:]).parts
            and line.endswith(".pyc")
        )
    ]
    if commit != expected_commit or dirty:
        raise ValueError(
            f"Upstream source differs from pinned clean repository: {root}"
        )
    return commit


def prepend_import_path(path):
    path = str(Path(path).resolve())
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
