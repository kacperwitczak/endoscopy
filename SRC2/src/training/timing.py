"""Sampled synchronized stage timing; no CUDA barriers on ordinary updates."""

import json
import time
from collections import Counter
from contextlib import contextmanager

import torch


class TrainingTiming:
    def __init__(self, output, device, settings):
        self.output, self.device = output, torch.device(device)
        self.enabled = settings.get("enabled", False)
        self.every = settings.get("every_updates", 50)
        self.warmup = settings.get("warmup_updates", 3)
        self.active = False

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def start(self, step):
        self.active = self.enabled and (step <= self.warmup or step % self.every == 0)
        self.times = Counter()
        if self.active:
            self.synchronize()
            self.started = time.perf_counter()

    @contextmanager
    def stage(self, name, cuda=True):
        if not self.active:
            yield
            return
        if cuda:
            self.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                self.synchronize()
            self.times[name] += time.perf_counter() - started

    def write(self, record):
        with self.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def finish(self, step, epoch, images, microbatches):
        if not self.active:
            return
        self.synchronize()
        elapsed = time.perf_counter() - self.started
        record = {
            "kind": "update_profile",
            "step": step,
            "epoch": epoch,
            "warmup": step <= self.warmup,
            "images": images,
            "microbatches": microbatches,
            "seconds": elapsed,
            "seconds_per_image": elapsed / images,
            "seconds_per_microbatch": elapsed / microbatches,
            "stages_seconds": dict(self.times),
            "other_seconds": max(0, elapsed - sum(self.times.values())),
            "cuda_allocated_gib": torch.cuda.memory_allocated(self.device) / 2**30
            if self.device.type == "cuda"
            else None,
            "measurement": "Synchronized stage wall times on sampled updates; disables overlap for measurement only",
        }
        self.write(record)
        label = "warmup" if record["warmup"] else "sample"
        print(
            f"Profile {label} update {step} ({images} images, {microbatches} microbatches): "
            + " | ".join(f"{k}={v:.3f}s" for k, v in self.times.items()),
            flush=True,
        )

    @contextmanager
    def operation(self, name, step):
        if not self.enabled:
            yield
            return
        self.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            self.synchronize()
            elapsed = time.perf_counter() - started
            self.write(
                {
                    "kind": "operation",
                    "operation": name,
                    "step": step,
                    "seconds": elapsed,
                }
            )
            print(f"Profile {name} at step {step}: {elapsed:.2f}s", flush=True)
