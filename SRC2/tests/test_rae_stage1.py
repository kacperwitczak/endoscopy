import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from test_gastronet_rae import fixture

from src.data.preprocessing import PreprocessConfig
from src.data.reconstruction import (
    ReconstructionDataset,
    ReconstructionSampler,
    reconstruction_split,
)
from src.data.splits import validate_splits
from src.evaluation.reconstruction_streaming import summarize
from src.models.generators.gastronet_rae import publish_decoder
from src.training.decoder_ema import DecoderEMA
from src.utils.reconstruction_checkpoints import restore_state, save_state


class Stage1Tests(unittest.TestCase):
    def test_full_epoch_covers_all_rows_and_exact_resume_with_supplements(self):
        rows = [
            {"domain": "CE" if i < 14 else "ENDO", "label": str(i % 3)}
            for i in range(19)
        ]
        sampler = ReconstructionSampler(rows, 42, 0.25, epoch=3)
        order = list(sampler)
        self.assertEqual(len(order), 24)
        self.assertEqual({i for i, _, _ in order}, set(range(19)))
        self.assertEqual(
            order[7:], list(ReconstructionSampler(rows, 42, 0.25, epoch=3, start=7))
        )
        self.assertNotEqual(order, list(ReconstructionSampler(rows, 42, 0.25, epoch=4)))

    def test_group_split_retains_test_and_single_video_classes_in_train(self):
        source = {"train": [], "validation": [], "test": []}
        for i in range(8):
            for j in range(3):
                source["train"].append(
                    {
                        "path": f"ce/{i}/{j}",
                        "domain": "CE",
                        "label": "singleton"
                        if i == 0
                        else ("rare" if i < 3 else "normal"),
                        "video_id": f"v{i}",
                        "pixel_sha256": f"{i}:{j}",
                    }
                )
        for i in range(12):
            source["validation"].append(
                {"path": f"endo/{i}", "domain": "ENDO", "label": str(i % 2)}
            )
        source["test"] = [
            {"path": "test", "domain": "CE", "label": "normal", "video_id": "test"}
        ]
        result = reconstruction_split(source, trials=128)
        self.assertEqual(result, reconstruction_split(source, trials=128))
        self.assertIs(result["test"], source["test"])
        validate_splits(result)
        self.assertEqual(
            {r["label"] for r in result["train"] if r["domain"] == "CE"},
            {"singleton", "rare", "normal"},
        )
        self.assertEqual(
            {r["label"] for r in result["validation"] if r["domain"] == "CE"},
            {"rare", "normal"},
        )
        self.assertEqual(len(result["train"]) + len(result["validation"]), 36)

    def test_dataset_stateless_augmentation_without_per_fetch_hashing(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            rng = np.random.default_rng(42)
            Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(
                path
            )
            rows = [{"path": str(path)}]
            dataset = ReconstructionDataset(
                rows,
                PreprocessConfig(size=32, horizontal_flip=True, max_crop_fraction=0.1),
                42,
                True,
            )
            first, _ = dataset[(0, 2, 7)]
            second, _ = dataset[(0, 2, 7)]
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            self.assertEqual(first.shape, (3, 32, 32))
            self.assertGreaterEqual(float(first.min()), -1)
            self.assertLessEqual(float(first.max()), 1)

    def test_equal_domain_selection_and_macro_class_metrics(self):
        rows = [{"domain": "CE", "label": "normal", "pixel_l1": 0.0, "ssim": 1.0}] * 10
        rows += [{"domain": "ENDO", "label": "rare", "pixel_l1": 1.0, "ssim": 0.0}]
        result = summarize(rows)
        self.assertAlmostEqual(result["mean"]["all"]["pixel_l1"], 1 / 11)
        self.assertEqual(result["balanced_domain_mean"]["pixel_l1"], 0.5)
        self.assertEqual(result["macro_class_mean"]["ENDO"]["pixel_l1"], 1.0)

    def test_ema_scheduler_rng_and_exact_next_optimizer_update(self):
        torch.manual_seed(42)
        model = fixture()
        opt = torch.optim.AdamW(model.decoder.parameters(), lr=0.01)
        schedule = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
        ema = DecoderEMA(model.decoder, 0.8)
        cfg = {"generator": {"type": "gastronet_rae"}, "ema_decay": 0.8}
        provenance = {"encoder": model.provenance, "selection_digest": "fixture"}

        def update(net, optimizer, scheduler, average):
            optimizer.zero_grad(set_to_none=True)
            z = torch.randn(1, 8, 2, 2)
            net.decode_latent(z, 32).square().mean().backward()
            optimizer.step()
            scheduler.step()
            average.update(net.decoder)

        update(model, opt, schedule, ema)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoints/latest.pt"
            save_state(
                checkpoint,
                model,
                opt,
                cfg,
                1,
                provenance,
                0.4,
                {"scheduler": schedule, "ema": ema},
            )
            python_draw, numpy_draw = random.random(), np.random.random()
            update(model, opt, schedule, ema)
            fresh = fixture()
            fresh_opt = torch.optim.AdamW(fresh.decoder.parameters(), lr=0.01)
            fresh_sched = torch.optim.lr_scheduler.ExponentialLR(fresh_opt, gamma=0.9)
            fresh_ema = DecoderEMA(fresh.decoder, 0.8)
            restore_state(
                checkpoint,
                fresh,
                fresh_opt,
                cfg,
                provenance,
                {"scheduler": fresh_sched, "ema": fresh_ema},
            )
            self.assertEqual(random.random(), python_draw)
            self.assertEqual(np.random.random(), numpy_draw)
            update(fresh, fresh_opt, fresh_sched, fresh_ema)
            for key, value in model.decoder.state_dict().items():
                torch.testing.assert_close(
                    value, fresh.decoder.state_dict()[key], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    ema.weights[key], fresh_ema.weights[key], rtol=0, atol=0
                )
            self.assertEqual(schedule.get_last_lr(), fresh_sched.get_last_lr())
            export = Path(temporary) / "best.pt"
            publish_decoder(export, checkpoint)
            state = torch.load(export, weights_only=True)
            saved = torch.load(checkpoint, weights_only=False)
            for key, value in saved["training_state"]["ema"].items():
                torch.testing.assert_close(value, state["decoder"][key], rtol=0, atol=0)

    def test_ema_validation_temporarily_swaps_then_restores_live_weights(self):
        module = torch.nn.Linear(2, 2)
        ema = DecoderEMA(module, 0.5)
        with torch.no_grad():
            module.weight.add_(2)
        expected = module.weight.detach().clone()
        with ema.apply(module):
            torch.testing.assert_close(module.weight, expected - 2)
        torch.testing.assert_close(module.weight, expected, rtol=0, atol=0)

    def test_affine_free_features_have_normalized_patch_channels(self):
        class RawEncoder(torch.nn.Module):
            embed_dim = 8

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

            def get_intermediate_layers(self, x, n, reshape, norm):
                self.norm_requested = norm
                values = (
                    torch.arange(8, dtype=x.dtype)
                    .view(1, 8, 1, 1)
                    .expand(len(x), 8, 2, 2)
                )
                return [values for _ in n]

        model = fixture()
        model.encoder = RawEncoder()
        model.affine_free_norm = True
        features = model(torch.rand(1, 3, 32, 32) * 2 - 1, [11], encode_only=True)[0]
        torch.testing.assert_close(
            features.mean(1), torch.zeros_like(features[:, 0]), atol=1e-5, rtol=0
        )
        self.assertFalse(model.encoder.norm_requested)
        torch.testing.assert_close(
            features.var(1, unbiased=False),
            torch.ones_like(features[:, 0]),
            atol=1e-5,
            rtol=0,
        )
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
