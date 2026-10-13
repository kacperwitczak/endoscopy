import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import PreprocessConfig
from src.data.reconstruction import ReconstructionDataset
from src.data.reconstruction_cache import ReconstructionCache, prepare_cache


class ReconstructionCacheTests(unittest.TestCase):
    def test_cache_matches_live_targets_and_random_flip_without_image_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "source.png"
            Image.fromarray(
                np.random.default_rng(2).integers(0, 256, (39, 71, 3), dtype=np.uint8)
            ).save(image)
            rows = [{"path": str(image), "domain": "CE", "label": "fixture"}]
            prep = PreprocessConfig(size=32, horizontal_flip=True)
            with patch("src.data.reconstruction_cache.PROJECT_ROOT", root):
                prepare_cache("data/cache/rgb", rows, prep, workers=1)
                cache = ReconstructionCache("data/cache/rgb", rows, prep)
                cached = ReconstructionDataset(
                    rows, prep, 42, True, cache, vertical_flip=True
                )
                live = ReconstructionDataset(rows, prep, 42, True, vertical_flip=True)
                expected = [live[(0, 1, slot)][0] for slot in range(64)]
                with (
                    patch(
                        "src.data.reconstruction.load_rgb",
                        side_effect=AssertionError("Unexpected source read"),
                    ),
                    patch(
                        "src.data.reconstruction.preprocess",
                        side_effect=AssertionError("Unexpected resize"),
                    ),
                ):
                    for slot, tensor in enumerate(expected):
                        torch.testing.assert_close(
                            cached[(0, 1, slot)][0], tensor, rtol=0, atol=0
                        )
                self.assertTrue(
                    any(not torch.equal(expected[0], tensor) for tensor in expected)
                )
                base = ReconstructionDataset(rows, prep, 42, False, cache)[0][0]
                orientations = {
                    base.numpy().tobytes(),
                    base.flip(1).numpy().tobytes(),
                    base.flip(2).numpy().tobytes(),
                    base.flip((1, 2)).numpy().tobytes(),
                }
                self.assertEqual(
                    {tensor.numpy().tobytes() for tensor in expected}, orientations
                )
                payload = pickle.dumps(cached)
                self.assertLess(len(payload), 10000)
                restored = pickle.loads(payload)
                torch.testing.assert_close(
                    restored[(0, 1, 0)][0], expected[0], rtol=0, atol=0
                )
                validation = ReconstructionDataset(
                    rows, prep, 42, False, cache, vertical_flip=True
                )
                torch.testing.assert_close(validation[0][0], base, rtol=0, atol=0)
                torch.testing.assert_close(
                    validation[(0, 2, 1)][0], validation[(0, 5, 9)][0], rtol=0, atol=0
                )
                batches = list(
                    torch.utils.data.DataLoader(
                        cached,
                        batch_size=1,
                        num_workers=1,
                        timeout=30,
                    )
                )
                torch.testing.assert_close(batches[0][0][0], live[0][0], rtol=0, atol=0)
                with patch(
                    "src.data.reconstruction_cache.load_rgb",
                    side_effect=AssertionError("Cache regenerated"),
                ):
                    prepare_cache("data/cache/rgb", rows, prep)
                with self.assertRaises(ValueError):
                    ReconstructionCache(
                        "data/cache/rgb", rows, PreprocessConfig(size=64)
                    )
                with self.assertRaises(ValueError):
                    ReconstructionCache(
                        "data/cache/rgb", [{**rows[0], "label": "changed"}], prep
                    )
                restored.cache.close()
                cache.close()

    def test_random_crop_cannot_be_baked_into_cache(self):
        with self.assertRaises(ValueError):
            prepare_cache(
                "data/cache/unused", [], PreprocessConfig(max_crop_fraction=0.05)
            )
