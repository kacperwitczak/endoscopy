import copy
import json
import unittest

import torch
from test_dino_generator import FixtureEncoder

from src.models.generators.gastronet_rae import GastroNetRAE
from src.models.rae_attention import enable_decoder_sdpa
from src.models.rae_runtime import activate_rae_runtime
from src.utils.config import PROJECT_ROOT, load_settings


class RAEOptimizationTests(unittest.TestCase):
    def test_full_vitxl_checkpoint_matches_all_learned_layer_shapes(self):
        lock = load_settings(PROJECT_ROOT / "rae_models.lock.yaml")
        repo = activate_rae_runtime(lock)
        from stage1.decoders.decoder import GeneralDecoder
        from stage1.decoders.utils import ViTMAEConfig

        params = json.loads(
            (repo / "configs/decoder/ViTXL/config.json").read_text(encoding="utf-8")
        )
        params.update(hidden_size=768, patch_size=16, image_size=384)
        # Check the actual XL model without allocating or training its weights.
        with torch.device("meta"):
            decoder = GeneralDecoder(ViTMAEConfig(**params), num_patches=576)
        pretrained = torch.load(
            PROJECT_ROOT / lock["model"]["decoder"],
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        self.assertEqual(set(pretrained), set(decoder.state_dict()))
        for key, value in decoder.state_dict().items():
            if key != "decoder_pos_embed":
                self.assertEqual(value.shape, pretrained[key].shape, key)
        self.assertEqual(len(decoder.decoder_layers), 28)
        self.assertEqual(decoder.decoder_embed.weight.shape, (1152, 768))
        self.assertEqual(decoder.decoder_pred.weight.shape, (768, 1152))
        self.assertEqual(pretrained["decoder_pos_embed"].shape, (1, 257, 1152))
        self.assertEqual(decoder.decoder_pos_embed.shape, (1, 577, 1152))
        self.assertFalse(decoder.decoder_pos_embed.requires_grad)

    def test_adapter_matches_official_rgb_decode_and_checkpointed_gradients(self):
        activate_rae_runtime(load_settings(PROJECT_ROOT / "rae_models.lock.yaml"))
        from stage1.decoders.decoder import GeneralDecoder
        from stage1.decoders.utils import ViTMAEConfig

        decoder = GeneralDecoder(
            ViTMAEConfig(
                hidden_size=8,
                decoder_hidden_size=16,
                decoder_num_hidden_layers=2,
                decoder_num_attention_heads=2,
                decoder_intermediate_size=32,
                patch_size=16,
                image_size=32,
            ),
            num_patches=4,
        )
        model = GastroNetRAE(
            FixtureEncoder(),
            decoder,
            {
                "encoder_size": 28,
                "precision": "float32",
                "gradient_checkpointing": False,
            },
            {},
        ).train()
        latent = torch.randn(2, 8, 2, 2)
        logits = decoder(latent.flatten(2).transpose(1, 2), drop_cls_token=False).logits
        self.assertEqual(logits.shape, (2, 4, 16 * 16 * 3))
        expected = (decoder.unpatchify(logits) * model.std + model.mean) * 2 - 1
        actual = model.decode_latent(latent, 32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            actual,
            torch.cat([model.decode_latent(z[None], 32) for z in latent]),
            rtol=1e-5,
            atol=1e-6,
        )
        actual.square().mean().backward()
        gradients = {
            key: p.grad.clone()
            for key, p in decoder.named_parameters()
            if p.grad is not None
        }
        model.zero_grad(set_to_none=True)
        decoder.gradient_checkpointing = True
        enable_decoder_sdpa(decoder)
        model.decode_latent(latent, 32).square().mean().backward()
        for key, parameter in decoder.named_parameters():
            if key in gradients:
                torch.testing.assert_close(
                    parameter.grad, gradients[key], rtol=1e-4, atol=1e-6
                )
        self.assertIsNone(decoder.decoder_pos_embed.grad)
        self.assertFalse(model.encoder.training)
        self.assertTrue(
            all(
                p.grad is None and not p.requires_grad
                for p in model.encoder.parameters()
            )
        )

    def test_sdpa_preserves_official_weights_outputs_and_gradients(self):
        activate_rae_runtime(load_settings(PROJECT_ROOT / "rae_models.lock.yaml"))
        from stage1.decoders.decoder import GeneralDecoder
        from stage1.decoders.utils import ViTMAEConfig

        config = ViTMAEConfig(
            hidden_size=8,
            decoder_hidden_size=16,
            decoder_num_hidden_layers=2,
            decoder_num_attention_heads=2,
            decoder_intermediate_size=32,
            patch_size=2,
            image_size=4,
        )
        original = GeneralDecoder(config, num_patches=4).eval()
        optimized = copy.deepcopy(original)
        before_keys = tuple(optimized.state_dict())
        enable_decoder_sdpa(optimized)
        self.assertEqual(tuple(optimized.state_dict()), before_keys)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(
                value, optimized.state_dict()[key], rtol=0, atol=0
            )
        a = torch.randn(2, 4, 8, requires_grad=True)
        b = a.detach().clone().requires_grad_(True)
        expected = original(a, drop_cls_token=False).logits
        actual = optimized(b, drop_cls_token=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        expected.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6)
        for parameter, other in zip(original.parameters(), optimized.parameters()):
            if parameter.grad is not None:
                torch.testing.assert_close(
                    parameter.grad, other.grad, rtol=1e-4, atol=1e-6
                )
        # Requests for maps and head masks must use the author's original path.
        attention = optimized.decoder_layers[0].attention.attention
        old_attention = original.decoder_layers[0].attention.attention
        hidden = torch.randn(2, 4, 16)
        for mask, maps in ((None, True), (torch.ones(1, 2, 1, 1), False)):
            expected = old_attention(hidden, mask, maps)
            actual = attention(hidden, mask, maps)
            for value, other in zip(expected, actual):
                torch.testing.assert_close(value, other, rtol=0, atol=0)
