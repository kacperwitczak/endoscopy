"""Atomic metadata writes resilient to transient Windows file sharing locks."""

import os
import tempfile
import time
from pathlib import Path


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # Unique names avoid collisions between writers and stale .tmp files.
        # Windows replacement requires this handle to be closed first.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                return
            except OSError as error:
                # AV/indexers/readers may briefly deny replacement on Windows.
                # Do not retry other errors or fall back to a non-atomic write.
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                    raise
                time.sleep(min(0.05 * 2**attempt, 1.0))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not hide the original failure or a successful write.
                pass
