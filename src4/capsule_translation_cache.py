"""Persist translated capsule frames with their ordered inputs and inference settings."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from benchamarks.shared.experiment import write_json

from .paths import sha256


def input_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        record = [row["sample_id"], sha256(row["image"])]
        digest.update((json.dumps(record) + "\n").encode("utf-8"))
    return digest.hexdigest()


def entry_path(root, signature):
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()
    return root / key


def cached_rows(entry, signature, rows):
    manifest = json.loads((entry / "mapping.json").read_text(encoding="utf-8"))
    sizes = manifest["frame_sizes"]
    if manifest["signature"] != signature or len(sizes) != len(rows):
        raise ValueError(f"Translation cache does not match the requested inputs: {entry}")
    result = []
    for index, (row, size) in enumerate(zip(rows, sizes, strict=True)):
        path = entry / "frames" / f"{index:05d}.png"
        if size <= 0 or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete cached translation: {path}")
        result.append(dict(row, image=str(path)))
    return result


@contextmanager
def translated_rows(output, variant, rows, generate, *, entry=None, signature=None, cache_only=False):
    if entry is not None and entry.exists():
        print(f"Using cached translations for {variant}: {entry}", flush=True)
        yield cached_rows(entry, signature, rows)
        return
    if cache_only:
        raise FileNotFoundError(f"No matching cached translations for {variant}: {entry}")

    parent = output if entry is None else entry.parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{variant}_", dir=parent) as temporary:
        print(f"Translating shared frames with {variant}", flush=True)
        staged = Path(temporary) / "entry"
        staged.mkdir()
        generated = generate(staged / "frames")
        if [(row["sample_id"], row["anatomy"]) for row in generated] != [
            (row["sample_id"], row["anatomy"]) for row in rows
        ]:
            raise ValueError(f"Translator returned misaligned frames for {variant}")
        if entry is None:
            yield generated
            return

        sizes = []
        for index, row in enumerate(generated):
            expected = staged / "frames" / f"{index:05d}.png"
            if Path(row["image"]) != expected:
                raise ValueError(f"Unexpected translated image path: {row['image']}")
            sizes.append(expected.stat().st_size)
        write_json(staged / "mapping.json", {"signature": signature, "frame_sizes": sizes})
        try:
            staged.rename(entry)
        except OSError:
            if not entry.is_dir():
                raise
        yield cached_rows(entry, signature, rows)
