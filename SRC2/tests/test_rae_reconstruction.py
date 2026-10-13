import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import PreprocessConfig, preprocess
from src.evaluation.rae_reconstruction import (
    choose_ce_examples,
    choose_class_samples,
    evaluate_rae,
    export_ce_examples,
    reconstruction_metrics,
)
from src.utils.config import write_json
from src.utils.files import file_hash


class RAEReconstructionTests(unittest.TestCase):
    def test_ce_examples_prefer_validation_and_fill_from_train_without_test(self):
        splits = {
            name: [
                {"path": f"{name}/{label}/{i}", "domain": "CE", "label": label}
                for label, count in (
                    ("shared", 10 if name == "train" else 3),
                    ("train-only", 10 if name == "train" else 0),
                )
                for i in range(count)
            ]
            for name in ("train", "validation", "test")
        }
        splits["validation"].append(
            {"path": "ENDO.png", "domain": "ENDO", "label": "endo-only"}
        )
        result = choose_ce_examples(splits, 8, 42)
        self.assertEqual(result, choose_ce_examples(splits, 8, 42))
        self.assertEqual(set(result), {"shared", "train-only"})
        self.assertEqual(
            [e["split"] for e in result["shared"]], ["validation"] * 3 + ["train"] * 5
        )
        self.assertEqual([e["split"] for e in result["train-only"]], ["train"] * 8)
        self.assertEqual(
            len(
                {e["record"]["path"] for examples in result.values() for e in examples}
            ),
            16,
        )

    def test_ce_export_saves_standalone_outputs_with_source_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw.png"
            Image.new("RGB", (48, 32), (128, 40, 10)).save(raw)
            row = {
                "path": str(raw),
                "domain": "CE",
                "label": "A/B",
                "file_sha256": file_hash(raw),
            }
            write_json(
                root / "splits.json",
                {"splits": {"train": [], "validation": [row], "test": []}},
            )
            config = {
                "seed": 42,
                "preprocessing": {"size": 256},
                "ce_examples": {"splits": str(root / "splits.json"), "per_class": 8},
            }
            target = export_ce_examples(torch.nn.Identity(), config, root, "cpu")
            saved = json.loads((target / "manifest.json").read_text())
            record = saved["records"][0]
            self.assertEqual(record["source_split"], "validation")
            self.assertEqual(record["source_path"], str(raw))
            self.assertEqual(record["label"], "A/B")
            path = target / record["generated_path"]
            self.assertTrue(path.resolve().is_relative_to(target.resolve()))
            with Image.open(path) as image:
                expected, _ = preprocess(Image.open(raw), PreprocessConfig(size=256))
                self.assertEqual(image.size, (256, 256))
                np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
            self.assertTrue((path.parent / "reconstructed_grid.png").is_file())
            self.assertTrue((path.parent / "input_vs_rae.png").is_file())

    def test_class_sampling_is_repeatable_caps_rare_classes_and_excludes_other_splits(
        self,
    ):
        splits = {
            name: [
                {
                    "path": f"{name}/{domain}/{label}/{i}",
                    "domain": domain,
                    "label": label,
                    "video_id": f"{name}/{domain}/{label}/{i}",
                }
                for domain in ("CE", "ENDO")
                for label, count in (("common", 8), ("rare", 1))
                for i in range(count)
            ]
            for name in ("train", "validation", "test")
        }
        rows, counts = choose_class_samples(splits, "validation", 4, 42)
        self.assertEqual(
            (rows, counts), choose_class_samples(splits, "validation", 4, 42)
        )
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(row["path"].startswith("validation/") for row in rows))
        self.assertEqual(len({row["path"] for row in rows}), 10)
        self.assertEqual([c["selected"] for c in counts], [4, 1, 4, 1])
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                choose_class_samples(splits, "validation", invalid, 42)
        with self.assertRaises(ValueError):
            choose_class_samples(splits, "test", 4, 42)
        splits["validation"][0]["video_id"] = splits["train"][0]["video_id"]
        with self.assertRaisesRegex(ValueError, "Leakage"):
            choose_class_samples(splits, "validation", 4, 42)

    def test_metric_clipping_is_consistent_and_reports_overshoot(self):
        x = torch.linspace(-1, 1, 3 * 16 * 16).reshape(1, 3, 16, 16)
        raw = (x + 1) / 2
        raw[:, :, 0, 0] = -3
        raw[:, :, 0, 1] = 4
        y, metrics = reconstruction_metrics(x, raw)
        expected = raw.clamp(0, 1) * 2 - 1
        torch.testing.assert_close(y, expected)
        from src.metrics.content_metrics import content_metrics

        independent = content_metrics(x, expected)
        for key, value in independent.items():
            self.assertEqual(metrics[key], value)
        mse = float(((x - expected) / 2).square().mean())
        self.assertAlmostEqual(metrics["psnr_db"], -10 * np.log10(mse), places=4)
        self.assertEqual(metrics["raw_rgb_min"], -3)
        self.assertEqual(metrics["raw_rgb_max"], 4)
        self.assertGreater(metrics["clipped_fraction"], 0)
        with self.assertRaises(FloatingPointError):
            reconstruction_metrics(x, torch.full_like(x, float("nan")))

    def test_zero_shot_identity_outputs_and_no_optimizer(self):
        class IdentityFixture(torch.nn.Module):
            def encode(self, x):
                self.source = x
                return torch.zeros(1, 768, 16, 16)

            def decode(self, z):
                return self.source

        x = torch.linspace(-1, 1, 3 * 256 * 256).reshape(1, 3, 256, 256)
        caches = {
            "validation": {
                "images": x,
                "records": [
                    {"path": "fixture.png", "domain": "CE", "label": "fixture"}
                ],
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result, shape = evaluate_rae(IdentityFixture(), caches, "cpu", output)
            means = result["validation"]["mean"]["all"]
            self.assertAlmostEqual(means["ssim"], 1.0, places=5)
            self.assertAlmostEqual(means["pixel_l1"], 0.0, places=6)
            self.assertAlmostEqual(means["edge_l1"], 0.0, places=6)
            self.assertEqual(shape, [1, 768, 16, 16])
            saved = np.load(output / "reconstructions.npz")["validation"]
            np.testing.assert_allclose(saved, x.numpy(), atol=1e-7)
            with Image.open(output / "samples/validation/000_CE.png") as image:
                self.assertEqual(image.size, (768, 280))
            self.assertFalse((output / "checkpoints").exists())
            self.assertEqual(result["validation"]["per_class"][0]["count"], 1)
            self.assertAlmostEqual(
                result["validation"]["macro_class_mean"]["CE"]["ssim"], 1.0, places=5
            )
            small_output = output / "without_archive"
            evaluate_rae(
                IdentityFixture(),
                caches,
                "cpu",
                small_output,
                save_tensors=False,
                log_every=50,
            )
            self.assertFalse((small_output / "reconstructions.npz").exists())


if __name__ == "__main__":
    unittest.main()
