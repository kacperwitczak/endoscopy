import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.training.timing import TrainingTiming


class TimingTests(unittest.TestCase):
    def test_disabled_profiling_never_synchronizes_or_creates_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "performance.jsonl"
            timer = TrainingTiming(output, "cuda:0", {"enabled": False})
            with patch(
                "torch.cuda.synchronize", side_effect=AssertionError("GPU barrier")
            ):
                timer.start(1)
                with timer.stage("decoder"):
                    pass
                timer.finish(1, 1, 16, 16)
                with timer.operation("checkpoint", 1):
                    pass
            self.assertFalse(output.exists())

    def test_sampled_timings_distinguish_updates_images_and_external_operations(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "performance.jsonl"
            timer = TrainingTiming(
                output,
                "cpu",
                {"enabled": True, "every_updates": 50, "warmup_updates": 3},
            )
            timer.start(49)
            with timer.stage("backward"):
                pass
            timer.finish(49, 1, 16, 16)
            self.assertFalse(output.exists())
            timer.start(50)
            with timer.stage("backward"):
                pass
            timer.finish(50, 1, 16, 16)
            with timer.operation("validation", 50):
                pass
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([r["kind"] for r in rows], ["update_profile", "operation"])
            self.assertFalse(rows[0]["warmup"])
            self.assertEqual(rows[0]["images"], 16)
            self.assertIn("backward", rows[0]["stages_seconds"])
            self.assertEqual(rows[1]["operation"], "validation")
