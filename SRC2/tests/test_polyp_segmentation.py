import unittest

import numpy as np
import torch
from PIL import Image

from src.evaluation.polyp_segmentation import (
    binary_overlap,
    prediction_stats,
    select_images,
)
from src.models.polyp_segmenter import segment_image


class FixedLogits(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, image):
        return torch.full((1, 1, 224, 224), self.value, device=image.device)


class PolypSegmentationTests(unittest.TestCase):
    def test_probability_is_not_normalized_per_image(self):
        image = Image.new("RGB", (47, 31), (120, 60, 30))
        for p in (0.2, 0.8):
            logits = float(np.log(p / (1 - p)))
            model = FixedLogits(logits).eval()
            probability, mask = segment_image(model, image)
            self.assertEqual(probability.shape, (31, 47))
            np.testing.assert_allclose(probability, p, atol=1e-6)
            self.assertTrue(np.all(mask == (p > 0.5)))
        with self.assertRaises(ValueError):
            segment_image(model, image, threshold=1)

    def test_empty_predictions_do_not_prove_consistency(self):
        empty = np.zeros((4, 4), bool)
        self.assertEqual(
            binary_overlap(empty, empty),
            {"dice": None, "iou": None, "both_empty": True},
        )
        a, b = empty.copy(), empty.copy()
        a[0, :2] = True
        b[0, 1:3] = True
        result = binary_overlap(a, b)
        self.assertEqual(result["dice"], 0.5)
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertEqual(binary_overlap(a, empty)["dice"], 0)
        with self.assertRaises(ValueError):
            binary_overlap(empty, np.zeros((3, 3)))

    def test_area_components_and_centroid(self):
        mask = np.zeros((4, 4), bool)
        mask[0, 0] = mask[3, 3] = True
        stats = prediction_stats(np.full((4, 4), 0.8), mask)
        self.assertEqual(stats["area_pixels"], 2)
        self.assertEqual(stats["components"], 2)
        self.assertEqual(stats["centroid_row_col"], [1.5, 1.5])
        with self.assertRaises(ValueError):
            prediction_stats(np.full((4, 4), np.nan), mask)

    def test_deterministic_selection_excludes_translator_frames(self):
        def record(i, domain, label):
            return {
                "path": str(i),
                "file_sha256": str(i),
                "domain": domain,
                "label": label,
            }

        manifest = {
            "splits": {
                "train": [record(i, "CE", "Polyp") for i in range(12)],
                "validation": [record(20, "ENDO", "polyps")],
            }
        }
        selection = {
            "split": "train",
            "exploratory_train": True,
            "per_class": 4,
            "ce_labels": ["Polyp"],
            "endo_control_split": "validation",
            "endo_control_labels": ["polyps"],
        }
        first, _ = select_images(manifest, selection, 42, {"0"}, {"1"})
        self.assertEqual(first, select_images(manifest, selection, 42, {"0"}, {"1"})[0])
        self.assertFalse({"0", "1"} & {r["path"] for r in first})
        self.assertEqual(len(first), 5)
        with self.assertRaises(ValueError):
            select_images(manifest, {**selection, "exploratory_train": False}, 42)
        with self.assertRaises(ValueError):
            select_images(manifest, {**selection, "ce_labels": ["missing"]}, 42)
