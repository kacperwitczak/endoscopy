import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import PreprocessConfig
from src.training.trainer import prepare_preview, validation


class PreviewGenerator(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.fail = fail
        self.modes = []

    def forward(self, x):
        self.modes.append((self.training, torch.is_grad_enabled()))
        random.random()
        np.random.rand()
        torch.rand(1)
        if self.fail:
            raise ValueError("Preview failure")
        return x * self.weight


class SampleTests(unittest.TestCase):
    def setup_randomness(self):
        random.seed(19)
        np.random.seed(19)
        torch.manual_seed(19)

    def next_draws(self):
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    def test_preview_layout_no_grad_and_rng_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "input.png"
            Image.new("RGB", (64, 32), (200, 30, 10)).save(image)
            network = PreviewGenerator().train()
            model = SimpleNamespace(netG=network, device=torch.device("cpu"))
            self.setup_randomness()
            expected = self.next_draws()
            self.setup_randomness()
            folder = Path(tmp) / "step_000100"
            score = validation(
                model, [{"path": str(image)}], PreprocessConfig(size=32), folder
            )
            self.assertEqual(self.next_draws(), expected)
            self.assertEqual(score, 0)
            self.assertEqual(network.modes, [(False, False)])
            self.assertTrue(network.training)
            self.assertIsNone(network.weight.grad)
            with Image.open(folder / "000.png") as grid:
                self.assertEqual(grid.size, (64, 32))
                self.assertEqual(
                    grid.crop((0, 0, 32, 32)).tobytes(),
                    grid.crop((32, 0, 64, 32)).tobytes(),
                )

    def test_preview_failure_restores_mode_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "input.png"
            Image.new("RGB", (32, 32)).save(image)
            for was_training in (True, False):
                network = PreviewGenerator(fail=True).train(was_training)
                model = SimpleNamespace(netG=network, device=torch.device("cpu"))
                self.setup_randomness()
                expected = self.next_draws()
                self.setup_randomness()
                with self.assertRaisesRegex(ValueError, "Preview failure"):
                    validation(model, [{"path": str(image)}], PreprocessConfig(size=32))
                self.assertEqual(network.training, was_training)
                self.assertEqual(self.next_draws(), expected)

    def test_batched_cached_preview_matches_individual_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i in range(5):
                path = Path(tmp) / f"input{i}.png"
                Image.new("RGB", (64, 32), (30 * i, 20, 180)).save(path)
                rows.append({"path": str(path)})
            model = SimpleNamespace(netG=PreviewGenerator(), device=torch.device("cpu"))
            with torch.no_grad():
                model.netG.weight.fill_(0.5)
            config = PreprocessConfig(size=32)
            individual, batched = Path(tmp) / "single", Path(tmp) / "batched"
            score_a = validation(model, rows, config, individual, batch_size=1)
            model.netG.modes.clear()
            cached = prepare_preview(rows, config)
            # Remove sources to prove repeated previews use cached processed data.
            for row in rows:
                Path(row["path"]).unlink()
            score_b = validation(
                model, rows, config, batched, batch_size=2, prepared=cached
            )
            self.assertGreater(score_a, 0)
            self.assertAlmostEqual(score_a, score_b, places=7)
            self.assertEqual(len(model.netG.modes), 3)
            for i in range(5):
                self.assertEqual(
                    (individual / f"{i:03d}.png").read_bytes(),
                    (batched / f"{i:03d}.png").read_bytes(),
                )
