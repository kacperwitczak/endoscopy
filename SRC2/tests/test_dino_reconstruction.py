import tempfile
import unittest
from pathlib import Path

import torch
from test_dino_generator import FixtureEncoder, spec

from src.evaluation.reconstruction import decode_latent
from src.losses.reconstruction import ReconstructionLoss
from src.models.generators.dino import DinoGenerator
from src.utils.reconstruction_checkpoints import restore_state, save_state


class ReconstructionTests(unittest.TestCase):
    def test_perceptual_gradient_and_frozen_weights(self):
        class Perceptual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, a, b):
                return self.scale * (a - b).square().mean()

        frozen = Perceptual()
        weights = {
            "lambda_l1": 0.0,
            "lambda_ssim": 0.0,
            "lambda_edge": 0.0,
            "lambda_lpips": 0.1,
        }
        criterion = ReconstructionLoss(weights, frozen).train()
        source = torch.rand(1, 3, 32, 32) * 2 - 1
        generated = (source * 0.5).detach().requires_grad_(True)
        loss, terms = criterion(source, generated)
        loss.backward()
        self.assertIn("lpips", terms)
        self.assertGreater(float(generated.grad.abs().sum()), 0)
        self.assertFalse(frozen.training)
        self.assertFalse(frozen.scale.requires_grad)
        self.assertIsNone(frozen.scale.grad)
        with self.assertRaisesRegex(ValueError, "requires"):
            ReconstructionLoss(weights)

    def test_loss_identity_and_gradient(self):
        criterion = ReconstructionLoss(
            {"lambda_l1": 1.0, "lambda_ssim": 0.5, "lambda_edge": 2.0}
        )
        x = torch.rand(2, 3, 28, 28) * 2 - 1
        identity, _ = criterion(x, x)
        self.assertLess(abs(float(identity)), 1e-5)
        y = (x * 0.5).detach().requires_grad_(True)
        loss, terms = criterion(x, y)
        loss.backward()
        self.assertGreater(float(loss.detach()), 0)
        self.assertEqual(set(terms), {"l1", "ssim_loss", "edge"})
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertGreater(float(y.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            ReconstructionLoss(
                {"lambda_l1": 0.0, "lambda_ssim": 0.0, "lambda_edge": 0.0}
            )

    def test_cached_forward_matches_generator(self):
        network = DinoGenerator(FixtureEncoder(), spec())
        x = torch.rand(1, 3, 32, 32) * 2 - 1
        with torch.no_grad():
            latent = torch.cat(network(x, [11], encode_only=True), dim=1)
            expected = network(x)
            actual = decode_latent(network, latent, 32)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_checkpoint_load_and_exact_next_step(self):
        torch.manual_seed(42)
        network = DinoGenerator(FixtureEncoder(), spec())
        optimizer = torch.optim.Adam(
            [p for p in network.parameters() if p.requires_grad], lr=0.001
        )
        latent = torch.randn(1, 8, 2, 2)
        target = torch.rand(1, 3, 32, 32) * 2 - 1

        def update(model, opt):
            opt.zero_grad()
            (decode_latent(model, latent, 32) - target).square().mean().backward()
            opt.step()

        update(network, optimizer)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            config, provenance = {"seed": 42}, {"weights_sha256": "fixture"}
            save_state(path, network, optimizer, config, 1, provenance, 0.5)
            update(network, optimizer)
            fresh = DinoGenerator(FixtureEncoder(), spec())
            fresh_optimizer = torch.optim.Adam(
                [p for p in fresh.parameters() if p.requires_grad], lr=0.001
            )
            self.assertEqual(
                restore_state(path, fresh, fresh_optimizer, config, provenance),
                (1, 0.5),
            )
            update(fresh, fresh_optimizer)
            for name in ("adapter", "decoder", "to_rgb"):
                for key, value in getattr(network, name).state_dict().items():
                    torch.testing.assert_close(
                        value, getattr(fresh, name).state_dict()[key], rtol=0, atol=0
                    )
            self.assertTrue(all(p.grad is None for p in fresh.encoder.parameters()))
            with self.assertRaisesRegex(ValueError, "changed"):
                restore_state(
                    path,
                    fresh,
                    fresh_optimizer,
                    config,
                    {"weights_sha256": "different"},
                )


if __name__ == "__main__":
    unittest.main()
