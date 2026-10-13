import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.models.generators.dino import DinoGenerator
from src.models.generators.factory import generator_factory, validate_generator_spec
from src.utils.tensor_geometry import resize_bilinear


class FixtureEncoder(nn.Module):
    """Small differentiable token fixture; not a pretrained-quality test."""

    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 8, 1)

    def get_intermediate_layers(self, x, n, reshape, norm):
        assert reshape and norm
        base = F.avg_pool2d(self.projection(x), 14)
        return tuple(base + i for i in n)


def spec(layers=None):
    return {
        "type": "gastronet_dinov2",
        "weights": "fixture",
        "encoder_size": 28,
        "layers": layers or [11],
        "adapter_channels": 16,
        "residual_blocks": 1,
        "decoder_channels": [8, 4],
    }


class DinoGeneratorTests(unittest.TestCase):
    def test_separable_resize_matches_bilinear_values_and_gradients(self):
        for size in ((13, 17), (3, 4)):
            a = torch.randn(2, 3, 7, 9, dtype=torch.float64, requires_grad=True)
            b = a.detach().clone().requires_grad_(True)
            ours = resize_bilinear(a, size)
            reference = F.interpolate(
                b, size=size, mode="bilinear", align_corners=False
            )
            torch.testing.assert_close(ours, reference, rtol=1e-12, atol=1e-12)
            ours.square().sum().backward()
            reference.square().sum().backward()
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)

    def test_generated_image_gradient_survives_frozen_encoder(self):
        network = DinoGenerator(FixtureEncoder(), spec([5, 8, 11]))
        network.train()
        self.assertFalse(network.encoder.training)
        x = torch.rand(1, 3, 32, 32) * 2 - 1
        y = network(x)
        self.assertEqual(y.shape, x.shape)
        self.assertLessEqual(y.abs().max().item(), 1)
        # A proxy for NCE's query branch must reach generator parameters via DINO.
        query = network(y, [11], encode_only=True)[0]
        query.square().mean().backward()
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in network.adapter.parameters()
            )
        )
        self.assertTrue(
            all(
                not p.requires_grad and p.grad is None
                for p in network.encoder.parameters()
            )
        )
        self.assertEqual(
            network(x, [5, 8, 11], encode_only=True)[0].shape, (1, 8, 2, 2)
        )

    def test_rgb_normalization_dimensions_and_selected_layer_order(self):
        network = DinoGenerator(FixtureEncoder(), spec())
        x = torch.zeros(1, 3, 28, 28)
        x[:, 0] = 1
        x[:, 1:] = -1
        prepared = network.prepare_encoder_input(x)
        torch.testing.assert_close(
            prepared[0, :, 0, 0],
            torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225]),
        )
        with self.assertRaises(ValueError):
            network(torch.zeros(1, 3, 28, 42))
        with self.assertRaises(ValueError):
            network(x, [11, 5], encode_only=True)
        with self.assertRaises(ValueError):
            validate_generator_spec({**spec(), "encoder_size": 256})
        with self.assertRaises(ValueError):
            validate_generator_spec({**spec(), "layers": [12]})
        with self.assertRaises(ValueError):
            validate_generator_spec({**spec(), "unknown": 1})

    def test_factory_restored_after_success_and_exception(self):
        def original(*args, **kwargs):
            return "baseline"

        networks = SimpleNamespace(define_G=original)
        with patch(
            "src.models.generators.factory.create_generator", return_value="dino"
        ):
            with generator_factory(networks, spec(), "cpu"):
                self.assertEqual(
                    networks.define_G(3, 3, 64, "gastronet_dinov2"), "dino"
                )
                self.assertEqual(
                    networks.define_G(3, 3, 64, "resnet_9blocks"), "baseline"
                )
            self.assertIs(networks.define_G, original)
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                with generator_factory(networks, spec(), "cpu"):
                    raise RuntimeError("fixture")
            self.assertIs(networks.define_G, original)


if __name__ == "__main__":
    unittest.main()
