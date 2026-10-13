import tempfile
import unittest
from pathlib import Path

import torch
from test_dino_generator import FixtureEncoder
from torch import nn
from torch.nn import functional as F

from src.evaluation.reconstruction import decode_latent
from src.models.generators.gastronet_rae import (
    GastroNetRAE,
    publish_decoder,
    validate_rae_spec,
)
from src.utils.reconstruction_checkpoints import restore_state, save_state


class FixtureDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 3)

    def forward(self, tokens, drop_cls_token=False):
        self.last_shape = tokens.shape
        return type("Output", (), {"logits": self.projection(tokens)})()

    def unpatchify(self, logits):
        grid = int(logits.shape[1] ** 0.5)
        return F.interpolate(
            logits.transpose(1, 2).reshape(-1, 3, grid, grid),
            scale_factor=16,
            mode="nearest",
        )


def fixture():
    return GastroNetRAE(
        FixtureEncoder(),
        FixtureDecoder(),
        {"encoder_size": 28, "precision": "float32"},
        {"representation_contract": {"fixture": True}},
    )


class GastroNetRAETests(unittest.TestCase):
    def test_full_channels_and_cached_path_match(self):
        model = fixture().eval()
        x = torch.rand(1, 3, 32, 32) * 2 - 1
        with torch.no_grad():
            latent = model(x, [11], encode_only=True)[0]
            expected = model(x)
            actual = decode_latent(model, latent, 32)
        self.assertEqual(model.decoder.last_shape, (1, 4, 8))
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertEqual(actual.shape, x.shape)
        self.assertFalse(hasattr(model, "adapter"))

    def test_query_gradient_reaches_decoder_and_encoder_stays_frozen(self):
        model = fixture().train()
        x = torch.rand(1, 3, 32, 32) * 2 - 1
        generated = model(x)
        generated.retain_grad()
        features = model(generated, [2, 11], encode_only=True)
        sum(feature.square().mean() for feature in features).backward()
        self.assertGreater(float(generated.grad.abs().sum()), 0)
        self.assertGreater(float(model.decoder.projection.weight.grad.abs().sum()), 0)
        self.assertFalse(model.encoder.training)
        self.assertTrue(
            all(
                p.grad is None and not p.requires_grad
                for p in model.encoder.parameters()
            )
        )

    def test_checkpoint_resume_and_decoder_export(self):
        model = fixture()
        opt = torch.optim.Adam(model.decoder.parameters(), lr=0.001, foreach=False)
        config = {"generator": {"type": "gastronet_rae"}}
        provenance = {"encoder": model.provenance, "selection_digest": "fixture"}
        latent = torch.randn(1, 8, 2, 2)

        def update(net, optimizer):
            optimizer.zero_grad()
            net.decode_latent(latent, 32).square().mean().backward()
            optimizer.step()

        update(model, opt)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoints/latest.pt"
            save_state(path, model, opt, config, 1, provenance, 0.25)
            update(model, opt)
            fresh = fixture()
            fresh_opt = torch.optim.Adam(
                fresh.decoder.parameters(), lr=0.001, foreach=False
            )
            self.assertEqual(
                restore_state(path, fresh, fresh_opt, config, provenance), (1, 0.25)
            )
            update(fresh, fresh_opt)
            for key, value in model.decoder.state_dict().items():
                torch.testing.assert_close(
                    value, fresh.decoder.state_dict()[key], rtol=0, atol=0
                )
            export = Path(temporary) / "decoder.pt"
            sha = publish_decoder(export, path)
            state = torch.load(export, weights_only=True)
            self.assertEqual(len(sha), 64)
            self.assertEqual(state["format"], "gastronet_rae_decoder_v1")
            self.assertEqual(
                state["contract"], provenance["encoder"]["representation_contract"]
            )
            self.assertEqual(state["training"]["step"], 1)
            self.assertNotIn("optimizer", state)

    def test_generator_spec_validation(self):
        validate_rae_spec({"type": "gastronet_rae", "weights": "fixture"})
        for changes in (
            {"encoder_size": 256},
            {"layers": [2, 11]},
            {"precision": "fp16"},
            {"adapter_channels": 256},
        ):
            with self.assertRaises(ValueError):
                validate_rae_spec(
                    {"type": "gastronet_rae", "weights": "fixture", **changes}
                )


if __name__ == "__main__":
    unittest.main()
