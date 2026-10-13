import unittest

import numpy as np
import torch
from PIL import Image

from src.exploration.features import (
    intermediate_layer_gallery,
    prepare_input,
    unpack_features,
)
from src.models.encoders.gastronet import load_gastronet_dinov2, teacher_backbone
from src.utils.config import PROJECT_ROOT

WEIGHTS = PROJECT_ROOT / "assets/weights/dinov2.pth"


class GastroNetContracts(unittest.TestCase):
    def test_final_gallery_keeps_patch_pca_and_cls_image_mapping(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        patches = np.random.default_rng(42).normal(size=(3, 2, 2, 8)).astype(np.float32)
        cls = np.arange(24, dtype=np.float32).reshape(3, 8)
        indices = [2, 0]
        pages = intermediate_layer_gallery(
            {11: patches[indices]},
            [Image.new("RGB", (28, 28))] * 3,
            np.ones((3, 2, 2), dtype=bool),
            ["a", "b", "c"],
            indices,
            rows_per_page=1,
            final_features={"patches": patches, "cls": cls},
        )
        try:
            self.assertEqual(len(pages), 2)
            for fig, index in zip(pages, indices):
                self.assertEqual(len(fig.axes), 4)
                np.testing.assert_allclose(
                    fig.axes[-1].lines[0].get_ydata(), cls[index]
                )
                np.testing.assert_allclose(
                    fig.axes[1].images[0].get_array(), fig.axes[2].images[0].get_array()
                )
        finally:
            for fig in pages:
                plt.close(fig)

    def test_patch14_rgb_normalization_and_aspect(self):
        image = Image.new("RGB", (100, 50), (255, 0, 0))
        canvas, tensor, geometry = prepare_input(image, 336, patch_size=14)
        self.assertEqual(geometry["resized"], (336, 168))
        self.assertEqual(tensor.shape, (3, 336, 336))
        self.assertEqual(canvas.size, (336, 336))
        np.testing.assert_allclose(
            tensor[:, 168, 168].numpy(),
            [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225],
            rtol=1e-6,
        )
        with self.assertRaises(ValueError):
            prepare_input(image, 512, patch_size=14)

    def test_native_registers_and_patch_offset(self):
        # Fixture marks special tokens differently to catch register/CLS leakage.
        prenorm = torch.ones(1, 581, 8)
        prenorm[:, :5] = 100
        output = {
            "x_norm_clstoken": torch.zeros(1, 8),
            "x_norm_regtokens": torch.ones(1, 4, 8),
            "x_norm_patchtokens": torch.zeros(1, 576, 8),
            "x_prenorm": prenorm,
        }
        values = unpack_features(output, 336, 336, patch_size=14)
        self.assertEqual(values["patches"].shape, (1, 24, 24, 8))
        self.assertEqual(values["registers"].shape, (1, 4, 8))
        np.testing.assert_allclose(values["prenorm_patch_norm"], np.sqrt(8))
        with self.assertRaises(ValueError):
            unpack_features(output, 448, 448, patch_size=14)


@unittest.skipUnless(WEIGHTS.is_file(), "User-supplied GastroNet checkpoint absent")
class LocalGastroNetCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkpoint = torch.load(
            WEIGHTS, weights_only=True, mmap=True, map_location="cpu"
        )

    def test_teacher_partition_and_prefixed_architecture(self):
        state, metadata = teacher_backbone(self.checkpoint)
        self.assertEqual(len(state), 176)
        self.assertEqual(metadata["checkpoint_image_size"], 336)
        self.assertEqual(metadata["checkpoint_position_grid"], [24, 24])
        self.assertEqual(len(metadata["excluded_pretraining_head"]), 8)
        self.assertFalse(any("dino_head" in key for key in state))
        prefixed = {
            "teacher": {"module." + k: v for k, v in self.checkpoint["teacher"].items()}
        }
        self.assertEqual(list(teacher_backbone(prefixed)[0]), list(state))

    def test_reject_missing_wrong_and_unknown_weights(self):
        teacher = dict(self.checkpoint["teacher"])
        teacher.pop("backbone.register_tokens")
        with self.assertRaisesRegex(ValueError, "Missing"):
            teacher_backbone({"teacher": teacher})
        teacher = dict(self.checkpoint["teacher"])
        teacher["backbone.register_tokens"] = torch.zeros(1, 0, 768)
        with self.assertRaisesRegex(ValueError, "four registers"):
            teacher_backbone({"teacher": teacher})
        teacher = dict(self.checkpoint["teacher"])
        teacher["unexpected"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            teacher_backbone({"teacher": teacher})
        with self.assertRaisesRegex(ValueError, "teacher"):
            teacher_backbone({})

    def test_strict_official_model_and_resolution_interpolation(self):
        model, metadata = load_gastronet_dinov2(WEIGHTS)
        self.assertTrue(
            all(not p.is_meta and not p.requires_grad for p in model.parameters())
        )
        self.assertFalse(model.training)
        self.assertEqual(
            metadata["weights_sha256"],
            "20ab749ec4bfdd53a79fc82784d04d9480d87d9f122b877d0f20c6f40aabdc44",
        )
        state, _ = teacher_backbone(self.checkpoint)
        incomplete = dict(state)
        incomplete.pop("norm.weight")
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            model.load_state_dict(incomplete, strict=True)
        with torch.inference_mode():
            # Contract test, not a representation quality test.
            for size in (28, 42):
                result = unpack_features(
                    model.forward_features(torch.zeros(1, 3, size, size)),
                    size,
                    size,
                    patch_size=14,
                )
                self.assertEqual(
                    result["patches"].shape, (1, size // 14, size // 14, 768)
                )
                self.assertEqual(result["registers"].shape, (1, 4, 768))


if __name__ == "__main__":
    unittest.main()
