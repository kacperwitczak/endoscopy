"""Bounded sequential NPY writes and durable, resumable cache progress."""

import os

import numpy as np


def read_header(stream, shape):
    version = np.lib.format.read_magic(stream)
    reader = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }.get(version)
    if reader is None:
        raise ValueError("Unsupported partial cache NPY version")
    actual, fortran, dtype = reader(stream)
    if actual != tuple(shape) or fortran or dtype != np.dtype("float16"):
        raise ValueError("Partial cache header differs from expected latent contract")
    return stream.tell()


class LatentWriter:
    """Write rows without mapping the entire output into Windows memory."""

    def __init__(self, path, shape, completed=0):
        self.shape = tuple(shape)
        self.row_bytes = int(np.prod(shape[1:])) * np.dtype("float16").itemsize
        self.completed = completed
        if not 0 <= completed <= shape[0]:
            raise ValueError("Invalid partial cache progress")
        exists = path.exists()
        if completed and not exists:
            raise ValueError("Recorded cache rows are missing")
        self.stream = path.open("r+b" if exists else "x+b", buffering=1024 * 1024)
        try:
            if exists:
                self.offset = read_header(self.stream, shape)
                if path.stat().st_size < self.offset + completed * self.row_bytes:
                    raise ValueError("Partial cache is shorter than saved progress")
            else:
                np.lib.format.write_array_header_2_0(
                    self.stream,
                    {
                        "descr": np.dtype("float16").str,
                        "fortran_order": False,
                        "shape": self.shape,
                    },
                )
                self.offset = self.stream.tell()
            self.stream.seek(self.offset + completed * self.row_bytes)
        except BaseException:
            self.stream.close()
            raise

    def append(self, row):
        row = np.asarray(row, dtype=np.float16, order="C")
        if row.shape != self.shape[1:] or self.completed >= self.shape[0]:
            raise ValueError("Unexpected latent row shape or row count")
        if not np.isfinite(row).all():
            raise ValueError("Cannot write nonfinite latent")
        self.stream.write(row.tobytes())
        self.completed += 1

    def sync(self):
        # Limit dirty output data to a small block, then record its progress.
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def finish(self):
        if self.completed != self.shape[0]:
            raise ValueError("Cannot finalize incomplete latent split")
        self.stream.truncate(self.offset + self.completed * self.row_bytes)
        self.sync()

    def close(self):
        self.stream.close()


def recoverable_rows(path, shape, block_rows=16):
    """Scan legacy mmap output in bounded reads, without accepting unwritten zeros.

    No contract can be inferred from this file: callers must separately check
    its encoded content against the current encoder and records before adoption.
    """
    per_row = int(np.prod(shape[1:]))
    with path.open("rb") as stream:
        read_header(stream, shape)
        count = 0
        while count < shape[0]:
            n = min(block_rows, shape[0] - count)
            values = np.frombuffer(stream.read(n * per_row * 2), dtype=np.float16)
            whole = values.size // per_row
            if not whole:
                return count
            rows = values[: whole * per_row].reshape(whole, *shape[1:])
            valid = np.isfinite(rows).reshape(whole, -1).all(1)
            # A frozen LayerNorm encoder cannot produce an entirely zero view.
            valid &= np.any(rows != 0, axis=tuple(range(2, rows.ndim))).all(1)
            bad = np.flatnonzero(~valid)
            if bad.size:
                return count + int(bad[0])
            count += whole
            if count % 512 == 0 or count == shape[0]:
                print(
                    f"Checking partial cache {path.name}: {count}/{shape[0]}",
                    flush=True,
                )
            if whole != n:
                return count
    return count


def read_row(path, shape, index):
    size = int(np.prod(shape[1:]))
    with path.open("rb") as stream:
        offset = read_header(stream, shape)
        stream.seek(offset + index * size * 2)
        values = np.frombuffer(stream.read(size * 2), dtype=np.float16)
    return values.reshape(shape[1:])
