import unittest

import torch
from torch import nn

from src.losses.cyclediff import (
    dcl_loss,
    discriminator_objective,
    generator_objective,
    structure_loss,
)
from src.models.cyclediff import CycleNetworks, TimeTranslator
from src.models.cyclediff_process import (
    corrupt,
    diffusion_loss,
    time_shift,
    translate_latent,
)


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 8, 1)

    def forward(self, x, t):
        return self.conv(x).chunk(2, dim=1)


def tiny_networks():
    return CycleNetworks(
        {
            "translator": dict(
                channels=4, width=8, depth=1, heads=2, grid=4, checkpointing=True
            ),
            "discriminator": dict(channels=4, width=32),
        },
        TinyDenoiser,
    )


WEIGHTS = dict(
    diffusion=0.05,
    cycle=10,
    identity=5,
    structure=0.5,
    adversarial=1,
    dcl=0.02,
    temperature=0.1,
)


class CycleDiffusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_path_heads_and_time_shift(self):
        z = torch.randn(2, 4, 4, 4)
        noise = torch.randn_like(z)
        torch.testing.assert_close(corrupt(z, torch.zeros(2), noise), z)
        torch.testing.assert_close(corrupt(z, torch.ones(2), noise), noise)
        grid = time_shift(torch.linspace(0, 1, 50))
        self.assertTrue(bool((grid[1:] > grid[:-1]).all()))
        self.assertEqual(float(grid[0]), 0)
        self.assertAlmostEqual(float(grid[-1]), 1)
        losses, _ = diffusion_loss(lambda x, t: (-z, noise), z, torch.rand(2), noise)
        self.assertEqual(float(sum(losses.values())), 0)
        with self.assertRaises(ValueError):
            corrupt(z, torch.rand(1), noise)

    def test_sampler_integrates_delta_t_sign_and_final_interval(self):
        z = torch.randn(1, 4, 4, 4)
        noise = torch.randn_like(z)

        def source(x, t):
            return -z, noise

        def target(x, t):
            return torch.zeros_like(z), noise

        for shifted in (False, True):
            output = translate_latent(
                z, source, target, lambda c, t: c, steps=7, shifted=shifted
            )
            torch.testing.assert_close(output, z, atol=2e-6, rtol=2e-6)
            shifted_output = translate_latent(
                z, source, target, lambda c, t: c - 0.2, steps=7, shifted=shifted
            )
            torch.testing.assert_close(shifted_output, z + 0.2, atol=2e-6, rtol=2e-6)
        # Large-magnitude semantic latents must never be clipped as RGB.
        torch.testing.assert_close(
            translate_latent(
                z * 10, lambda x, t: (-z * 10, noise), target, lambda c, t: c, steps=3
            ),
            z * 10,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_translator_identity_and_structure(self):
        x = torch.randn(2, 4, 4, 4, requires_grad=True)
        model = TimeTranslator(channels=4, width=8, depth=1, heads=2, grid=4)
        torch.testing.assert_close(model(x, torch.rand(2)), x)
        self.assertLess(float(structure_loss(x, x).detach()), 1e-10)

    def test_dcl_single_image_and_multiple_images(self):
        for batch in (1, 2):
            real = torch.randn(batch, 1, 4, 4, requires_grad=True)
            fake = torch.randn_like(real, requires_grad=True)
            value = dcl_loss(fake, real)
            value.backward()
            self.assertTrue(bool(torch.isfinite(real.grad).all()))
            self.assertTrue(bool(torch.isfinite(fake.grad).all()))
            self.assertGreater(float(real.grad.abs().sum()), 0)

    def test_joint_gradients_and_discriminator_isolation(self):
        torch.manual_seed(9)
        networks = tiny_networks()
        # Identity initialization makes cycle loss exactly zero; perturb heads
        # to test propagation of a nontrivial cycle, not just the diffusion MSE.
        for module in (networks.forward_translator, networks.reverse_translator):
            nn.init.normal_(module.output.weight, std=0.02)
        a, b = torch.randn(2, 4, 4, 4), torch.randn(2, 4, 4, 4)
        for module in (networks.disc_ce, networks.disc_endo):
            module.requires_grad_(False)
        total, losses, detached = generator_objective(
            networks,
            a,
            b,
            torch.rand(2),
            torch.randn_like(a),
            torch.randn_like(b),
            WEIGHTS,
        )
        losses["cycle"].backward()
        for module in networks.generators().values():
            self.assertGreater(
                sum(
                    float(p.grad.abs().sum())
                    for p in module.parameters()
                    if p.grad is not None
                ),
                0,
            )
        self.assertTrue(all(p.grad is None for p in networks.disc_ce.parameters()))
        networks.zero_grad(set_to_none=True)
        for module in (networks.disc_ce, networks.disc_endo):
            module.requires_grad_(True)
        disc, _ = discriminator_objective(networks, detached, WEIGHTS)
        disc.backward()
        self.assertTrue(
            all(
                p.grad is None
                for module in networks.generators().values()
                for p in module.parameters()
            )
        )
        self.assertGreater(
            sum(float(p.grad.abs().sum()) for p in networks.disc_ce.parameters()), 0
        )


if __name__ == "__main__":
    unittest.main()
