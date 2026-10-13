import unittest

import numpy as np
import torch
from PIL import Image

from src.exploration.features import (
    crop_roi,
    extract_intermediate_features,
    joint_patch_pca,
    nearest_indices,
    prepare_input,
    project_patch_pca,
    spatial_display,
    unpack_features,
)


class ExplorationTests(unittest.TestCase):
    def test_intermediate_tokens_keep_selected_image_and_layer_order(self):
        class FixtureEncoder(torch.nn.Module):
            def get_intermediate_layers(self, x, n):
                return [x.mean().expand(1, 4, 3) + layer for layer in n]

        tensors = [torch.ones(3, 32, 32), torch.ones(3, 32, 32) * 2]
        values = extract_intermediate_features(
            FixtureEncoder(), tensors, [1, 0], [0, 2]
        )
        self.assertEqual(list(values), [0, 2])
        self.assertEqual(values[0].shape, (2, 2, 2, 3))
        np.testing.assert_array_equal(values[0][0], 2)
        np.testing.assert_array_equal(values[0][1], 1)
        np.testing.assert_array_equal(values[2][0], 4)
        with self.assertRaisesRegex(ValueError, "increasing"):
            extract_intermediate_features(FixtureEncoder(), tensors, [0], [2, 0])
        with self.assertRaisesRegex(ValueError, "Image index"):
            extract_intermediate_features(FixtureEncoder(), tensors, [3], [0])

    def test_patch_count_and_register_offset(self):
        # Explicit fixture: tests token layout, not pretrained quality.
        output = {
            "x_norm_clstoken": torch.zeros(1, 8),
            "x_norm_patchtokens": torch.zeros(1, 256, 8),
            "x_norm_regtokens": torch.zeros(1, 4, 8),
            "x_prenorm": torch.ones(1, 261, 8),
        }
        values = unpack_features(output, 256, 256)
        self.assertEqual(values["patches"].shape, (1, 16, 16, 8))
        self.assertEqual(values["registers"].shape, (1, 4, 8))
        np.testing.assert_allclose(values["prenorm_patch_norm"], np.sqrt(8))
        with self.assertRaises(ValueError):
            unpack_features(output, 512, 512)

    def test_display_preserves_background_and_input_features(self):
        colors = np.ones((2, 2, 3), dtype=np.float32)
        valid = np.array([[1, 0], [1, 0]], dtype=bool)
        image = Image.new("RGB", (16, 8), (80, 120, 160))
        before = colors.copy()
        smooth, overlay = spatial_display(colors, valid, image)
        self.assertEqual(smooth.shape, (8, 16, 3))
        np.testing.assert_array_equal(smooth[:, 8:], 0)
        np.testing.assert_allclose(
            overlay[:, 8:], np.asarray(image, dtype=np.float32)[:, 8:] / 255
        )
        np.testing.assert_array_equal(colors, before)
        self.assertTrue((overlay >= 0).all() and (overlay <= 1).all())
        with self.assertRaises(ValueError):
            spatial_display(colors, valid, image, alpha=2)

    def test_display_alpha_zero_is_original(self):
        image = Image.new("RGB", (16, 16), (128, 40, 9))
        _, overlay = spatial_display(
            np.ones((2, 2, 3)), np.ones((2, 2), dtype=bool), image, alpha=0
        )
        np.testing.assert_allclose(overlay, np.asarray(image, dtype=np.float32) / 255)

    def test_roi_and_aspect_preservation(self):
        image = Image.new("RGB", (200, 100), "red")
        roi, pixels = crop_roi(image, (0.25, 0.25, 0.75, 0.75))
        self.assertEqual(pixels, (50, 25, 150, 75))
        self.assertEqual(roi.size, (100, 50))
        canvas, tensor, geometry = prepare_input(roi, 512)
        self.assertEqual(geometry["resized"], (512, 256))
        self.assertEqual(tensor.shape, (3, 512, 512))
        self.assertEqual(canvas.size, (512, 512))
        with self.assertRaises(ValueError):
            crop_roi(image, (-0.1, 0, 1, 1))
        with self.assertRaises(ValueError):
            prepare_input(image, 250)

    def test_roi_projection_uses_shared_pca_basis_and_scale(self):
        patches = np.random.default_rng(42).normal(size=(2, 4, 4, 8)).astype(np.float32)
        valid = np.ones((2, 4, 4), dtype=bool)
        valid[:, 0, 0] = False
        colors, pca = joint_patch_pca(patches, valid)
        again = project_patch_pca(patches[1:], valid[1:], pca)
        np.testing.assert_allclose(again, colors[1:], atol=1e-6)
        np.testing.assert_array_equal(again[:, 0, 0], 0)

    def test_retrieval_excludes_known_duplicates_and_same_video(self):
        records = [
            {"path": str(i), "domain": "CE", "video_id": v, "pixel_sha256": s}
            for i, (v, s) in enumerate([("a", "x"), ("a", "y"), ("b", "x"), ("c", "z")])
        ]
        matches = nearest_indices(np.ones((4, 8)), records, 0)
        self.assertEqual([i for i, _ in matches], [3])


if __name__ == "__main__":
    unittest.main()
