"""Paths and provenance for files produced by SRC4."""

import hashlib
from pathlib import Path

SRC4 = Path(__file__).resolve().parent
REPO = SRC4.parent


def output_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(SRC4):
        raise ValueError(f"SRC4 outputs must be under {SRC4}: {path}")
    return path


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
