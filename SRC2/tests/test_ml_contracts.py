import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.data.audit import inspect_record
from src.data.preprocessing import PreprocessConfig
from src.losses.edge_loss import EdgeLoss
from src.losses.identity_loss import identity_loss
from src.metrics.content_metrics import content_metrics
from src.utils.artifacts import create_run
from src.utils.config import load_settings
from src.utils.modes import evaluating


class MLContractsTests(unittest.TestCase):
    def test_yaml_duplicate_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text("batch_size: 1\nbatch_size: 8\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_settings(path)

    def test_rejected_resume_keeps_previous_run_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = create_run(root, "experiment", {"seed": 42}, {"source": "original"})
            checkpoint = run / "checkpoints/latest.pt"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            before = (
                (run / "config.yaml").read_bytes(),
                (run / "provenance.json").read_bytes(),
            )
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                create_run(
                    root, "experiment", {"seed": 1}, {"source": "original"}, checkpoint
                )
            self.assertEqual(
                before,
                (
                    (run / "config.yaml").read_bytes(),
                    (run / "provenance.json").read_bytes(),
                ),
            )
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                create_run(
                    root, "experiment", {"seed": 42}, {"source": "changed"}, checkpoint
                )
            self.assertEqual(
                json.loads((run / "provenance.json").read_text()),
                {"source": "original"},
            )

    def test_eval_restores_frozen_encoder_mode_even_on_failure(self):
        module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
        module.train()
        module[0].eval()
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with evaluating(module):
                self.assertFalse(module[1].training)
                raise RuntimeError("fixture")
        self.assertTrue(module.training)
        self.assertFalse(module[0].training)
        self.assertTrue(module[1].training)

    def test_losses_reject_broadcasting(self):
        source = torch.zeros(2, 3, 32, 32)
        target = source[:1]
        for criterion in (EdgeLoss(), identity_loss):
            with self.assertRaisesRegex(ValueError, "matching RGB"):
                criterion(source, target)

    def test_every_metric_uses_same_clipped_pixels_and_rejects_inf(self):
        source = torch.zeros(1, 3, 32, 32)
        generated = torch.ones_like(source) * 4
        expected = content_metrics(source, generated.clamp(-1, 1))
        self.assertEqual(content_metrics(source, generated), expected)
        generated[0, 0, 0, 0] = float("inf")
        with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
            content_metrics(source, generated)

    def test_preprocessing_rejects_invalid_numeric_config(self):
        for kwargs in (
            {"size": True},
            {"size": 32.5},
            {"max_crop_fraction": float("nan")},
            {"horizontal_flip": "false"},
            {"black_threshold": True},
        ):
            with self.assertRaises(ValueError):
                PreprocessConfig(**kwargs)

    def test_missing_audit_image_is_reported_as_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            row = inspect_record(
                {"path": str(Path(temporary) / "missing.png"), "domain": "CE"}
            )
            self.assertIn("FileNotFoundError", row["error"])


if __name__ == "__main__":
    unittest.main()
