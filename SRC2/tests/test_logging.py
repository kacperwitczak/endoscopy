import json
import tempfile
import unittest
from pathlib import Path

from src.utils.logging import TrainingHistory


class LoggingTests(unittest.TestCase):
    def test_sparse_history_and_epoch_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.jsonl"
            history = TrainingHistory(path, every=100)
            for step in range(1, 251):
                history.record(1, step, {"G": float(step)}, [0.0002], step, 250)
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([r["step"] for r in rows], [100, 200, 250])
            self.assertEqual(rows[-1]["epoch_mean_losses"]["G"], 125.5)

    def test_epoch_only_resets_means_and_avoids_duplicate_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            for every in (0, 100):
                path = Path(tmp) / f"history{every}.jsonl"
                history = TrainingHistory(path, every=every)
                for epoch in (1, 2):
                    for i in range(1, 101):
                        history.record(
                            epoch,
                            (epoch - 1) * 100 + i,
                            {"G": float(epoch)},
                            [0.0002],
                            i,
                            100,
                        )
                rows = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(rows), 2)
                self.assertEqual(
                    [r["epoch_mean_losses"]["G"] for r in rows], [1.0, 2.0]
                )

    def test_invalid_interval_rejected(self):
        for every in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                TrainingHistory("unused.jsonl", every)
