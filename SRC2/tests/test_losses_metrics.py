import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install requirements-models.txt")
class TorchTests(unittest.TestCase):
    def test_checkpoint_snapshots_survive_atomic_latest_replacement(self):
        from unittest.mock import patch

        from src.utils.checkpoints import clone_checkpoint

        for force_copy in (False, True):
            with (
                self.subTest(force_copy=force_copy),
                tempfile.TemporaryDirectory() as tmp,
            ):
                latest, best = Path(tmp) / "latest.pt", Path(tmp) / "best.pt"
                torch.save({"step": 1}, latest)
                if force_copy:
                    with patch(
                        "src.utils.checkpoints.os.link",
                        side_effect=OSError("No hardlinks"),
                    ):
                        clone_checkpoint(latest, best)
                else:
                    clone_checkpoint(latest, best)
                replacement = Path(tmp) / "replacement.pt"
                torch.save({"step": 2}, replacement)
                replacement.replace(latest)
                self.assertEqual(torch.load(best, weights_only=True)["step"], 1)
                self.assertEqual(torch.load(latest, weights_only=True)["step"], 2)

    def test_edge_zero_and_differentiable(self):
        from src.losses.edge_loss import EdgeLoss

        loss = EdgeLoss()
        image = torch.rand(1, 3, 20, 20) * 2 - 1
        self.assertEqual(float(loss(image, image)), 0)
        translated = torch.zeros_like(image, requires_grad=True)
        value = loss(image, translated)
        value.backward()
        self.assertTrue(torch.isfinite(translated.grad).all())
        self.assertGreater(float(translated.grad.abs().sum()), 0)

    def test_sobel_constant_no_border_edge(self):
        from src.losses.edge_loss import Sobel

        edge = Sobel()(torch.ones(1, 3, 10, 10))
        torch.testing.assert_close(edge, torch.zeros_like(edge))

    def test_feature_encoder_frozen_generator_gradient_preserved(self):
        from src.losses.feature_loss import FrozenFeatureLoss

        encoder = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 3), torch.nn.Dropout(0.5))
        loss = FrozenFeatureLoss(encoder).train()
        self.assertFalse(encoder.training)
        source = torch.zeros(1, 3, 20, 20)
        translated = torch.ones_like(source, requires_grad=True)
        loss(source, translated).backward()
        self.assertGreater(float(translated.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))

    def test_checkpoint_restores_optimizer_scheduler_and_rng(self):
        import random

        from src.utils.checkpoints import (
            read_checkpoint,
            restore_checkpoint,
            save_checkpoint,
        )
        from src.utils.seed import seed_everything

        seed_everything(5)
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(net.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        optimizer.zero_grad()
        net(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        scheduler.step()
        model = SimpleNamespace(
            model_names=["G"], netG=net, optimizers=[optimizer], schedulers=[scheduler]
        )
        expected = net(torch.ones(1, 2)).detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            save_checkpoint(path, model, {"seed": 5}, 1, 2)
            next_random = (
                random.random(),
                float(np.random.rand()),
                float(torch.rand(1)),
            )
            with torch.no_grad():
                net.weight.zero_()
            restore_checkpoint(read_checkpoint(path), model)
            torch.testing.assert_close(expected, net(torch.ones(1, 2)))
            self.assertEqual(
                next_random,
                (random.random(), float(np.random.rand()), float(torch.rand(1))),
            )
            self.assertEqual(scheduler.last_epoch, 1)
            self.assertTrue(optimizer.state)

    def test_invalid_gradient_stops_before_update(self):
        from src.training.trainer import install_guards

        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(net.parameters())
        model = SimpleNamespace(optimizers=[optimizer], loss_names=[])
        install_guards(model, 1e5)
        before = net.weight.detach().clone()
        net.weight.grad = torch.full_like(net.weight, float("nan"))
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        torch.testing.assert_close(net.weight, before)

    def test_content_identity(self):
        from src.metrics.content_metrics import content_metrics

        image = torch.rand(1, 3, 20, 20) * 2 - 1
        result = content_metrics(image, image)
        self.assertEqual(result["ssim"], 1)
        self.assertEqual(result["edge_l1"], 0)


if __name__ == "__main__":
    unittest.main()
