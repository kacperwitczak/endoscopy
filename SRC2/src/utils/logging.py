"""Sparse loss snapshots and epoch means, without retaining every batch in memory."""

import json
from pathlib import Path


class TrainingHistory:
    def __init__(self, path, every=100):
        if isinstance(every, bool) or not isinstance(every, int) or every < 0:
            raise ValueError(
                "history_every must be a nonnegative integer; 0 means epoch end only"
            )
        self.path, self.every = Path(path), every
        self.epoch = None
        self.totals = {}
        self.count = 0

    def record(self, epoch, step, losses, learning_rates, epoch_step, epoch_steps):
        if self.epoch != epoch:
            self.epoch, self.totals, self.count = epoch, {}, 0
        self.count += 1
        for key, value in losses.items():
            self.totals[key] = self.totals.get(key, 0.0) + value
        end = epoch_step == epoch_steps
        if not end and not (self.every and step % self.every == 0):
            return
        row = {
            "epoch": epoch,
            "step": step,
            "losses": losses,
            "learning_rates": learning_rates,
            "epoch_end": end,
        }
        if end:
            row["epoch_mean_losses"] = {
                key: value / self.count for key, value in self.totals.items()
            }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
