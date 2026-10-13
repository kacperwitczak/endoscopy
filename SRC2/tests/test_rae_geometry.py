import ast
import math
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from test_dino_generator import FixtureEncoder
from test_gastronet_rae import FixtureDecoder
from torchvision import transforms

from src.data.preprocessing import PreprocessConfig, preprocess
from src.models.generators.gastronet_rae import GastroNetRAE, create_gastronet_rae
from src.models.rae_runtime import activate_rae_runtime
from src.utils.config import PROJECT_ROOT, load_settings


class RAEGeometryTests(unittest.TestCase):
    def test_initializer_preserves_official_tensors_on_original_grid(self):
        repo = activate_rae_runtime(
            load_settings(PROJECT_ROOT / "rae_models.lock.yaml")
        )
        from stage1.decoders import GeneralDecoder
        from stage1.decoders.utils import ViTMAEConfig

        def small_decoder(config, num_patches):
            return GeneralDecoder(
                ViTMAEConfig(
                    hidden_size=8,
                    decoder_hidden_size=16,
                    decoder_num_hidden_layers=1,
                    decoder_num_attention_heads=2,
                    decoder_intermediate_size=32,
                    patch_size=16,
                    image_size=math.isqrt(num_patches) * 16,
                ),
                num_patches=num_patches,
            )

        official = small_decoder(None, 256).state_dict()
        # Deliberately distinct from freshly generated positional embeddings.
        official["decoder_pos_embed"] = official["decoder_pos_embed"] + 0.125
        for encoder_size in (224, 336):
            with (
                patch(
                    "src.models.encoders.gastronet.load_gastronet_dinov2",
                    return_value=(FixtureEncoder(), {"weights_sha256": "a" * 64}),
                ),
                patch(
                    "src.models.generators.gastronet_rae.activate_rae_runtime",
                    return_value=repo,
                ),
                patch("stage1.decoders.GeneralDecoder", side_effect=small_decoder),
                patch(
                    "src.models.generators.gastronet_rae.torch.load",
                    return_value=official,
                ),
                patch(
                    "src.models.generators.gastronet_rae.file_hash",
                    return_value="a" * 64,
                ),
            ):
                model = create_gastronet_rae(
                    {
                        "type": "gastronet_rae",
                        "weights": "fixture",
                        "encoder_size": encoder_size,
                    },
                    "cpu",
                )
            for key, value in model.decoder.state_dict().items():
                if key != "decoder_pos_embed" or encoder_size == 224:
                    torch.testing.assert_close(value, official[key], rtol=0, atol=0)
            self.assertFalse(model.decoder.decoder_pos_embed.requires_grad)

    def test_training_matches_official_torchvision_resize_and_crop(self):
        config = PreprocessConfig(geometry="rae")
        for size in ((541, 399), (337, 555), (128, 128), (384, 500)):
            image = Image.fromarray(
                np.random.default_rng(42).integers(
                    0,
                    256,
                    (size[1], size[0], 3),
                    dtype=np.uint8,
                )
            )
            actual, geometry = preprocess(image, config, True, random.Random(42))
            left, top, right, bottom = geometry["crop"]
            official = transforms.Compose(
                [
                    transforms.Resize(
                        384, interpolation=transforms.InterpolationMode.BICUBIC
                    ),
                    transforms.RandomCrop(256),
                ]
            )
            with patch.object(
                transforms.RandomCrop,
                "get_params",
                return_value=(
                    top,
                    left,
                    bottom - top,
                    right - left,
                ),
            ):
                expected = official(image)
            self.assertEqual(actual.tobytes(), expected.tobytes())
            repeated, _ = preprocess(image, config, True, random.Random(42))
            self.assertEqual(actual.tobytes(), repeated.tobytes())

    def test_validation_matches_actual_author_center_crop_function(self):
        source = PROJECT_ROOT / "third_party/rae/src/utils/train_utils.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "center_crop_arr"
        )
        # Execute just the unchanged author's function without importing distributed training.
        scope = {"Image": Image, "np": np}
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
            scope,
        )
        for size in ((1200, 1800), (541, 399), (127, 211)):
            image = Image.fromarray(
                np.random.default_rng(4).integers(
                    0,
                    256,
                    (size[1], size[0], 3),
                    dtype=np.uint8,
                )
            )
            actual, _ = preprocess(image, PreprocessConfig(geometry="rae"), False)
            expected = scope["center_crop_arr"](image, 256)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_encoder_resize_matches_official_rae_encode(self):
        activate_rae_runtime(load_settings(PROJECT_ROOT / "rae_models.lock.yaml"))
        from stage1.rae import RAE

        model = GastroNetRAE(
            FixtureEncoder(),
            FixtureDecoder(),
            {
                "encoder_size": 224,
                "input_resize": "bicubic",
                "precision": "float32",
            },
            {},
        )
        reference = RAE.__new__(RAE)
        torch.nn.Module.__init__(reference)
        reference.encoder = torch.nn.Identity()
        reference.encoder_input_size = 224
        reference.encoder_mean, reference.encoder_std = model.mean, model.std
        reference.reshape_to_2d = reference.do_normalization = False
        reference.noise_tau = 0
        reference.eval()
        x = torch.rand(2, 3, 256, 256) * 2 - 1
        torch.testing.assert_close(
            model.prepare_encoder_input(x),
            reference.encode((x + 1) / 2),
            rtol=0,
            atol=0,
        )
        self.assertEqual(model(x, [11], encode_only=True)[0].shape, (2, 8, 16, 16))
        with patch(
            "src.models.generators.gastronet_rae.resize_bilinear",
            side_effect=AssertionError("Unexpected output resize"),
        ):
            self.assertEqual(
                model.decode_latent(torch.randn(2, 8, 16, 16), 256).shape,
                (2, 3, 256, 256),
            )

    def test_official_geometry_rejects_other_augmentations(self):
        for options in (
            {"horizontal_flip": True},
            {"max_crop_fraction": 0.05},
            {"crop_black_border": True},
        ):
            with self.assertRaises(ValueError):
                PreprocessConfig(geometry="rae", **options)
