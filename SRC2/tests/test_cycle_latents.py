import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from test_gastronet_rae import fixture

from src.data.cycle_latents import LatentCache, encoding_contract, oriented
from src.utils.config import PROJECT_ROOT, load_settings, write_json
from src.utils.cycle_config import validate_cycle_config


class CycleLatentTests(unittest.TestCase):
    def test_public_rae_contract_and_gradients_are_preserved(self):
        model = fixture().eval()
        x = torch.randn(1, 3, 32, 32)
        z = model.encode(x)
        torch.testing.assert_close(
            z, model(x, [11], encode_only=True)[0], rtol=0, atol=0
        )
        torch.testing.assert_close(model.decode(z), model(x), rtol=0, atol=0)
        model.requires_grad_(False)
        z = z.detach().requires_grad_(True)
        model.decode(z).mean().backward()
        self.assertGreater(float(z.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_all_four_orientations(self):
        x = torch.arange(3 * 4 * 5).reshape(3, 4, 5)
        torch.testing.assert_close(oriented(x, 0), x)
        torch.testing.assert_close(oriented(x, 1), x.flip(-1))
        torch.testing.assert_close(oriented(x, 2), x.flip(-2))
        torch.testing.assert_close(oriented(x, 3), x.flip((-1, -2)))

    def test_cache_reuse_stateless_sampling_and_header_validation(self):
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/cyclediff_gastronet.yaml"
        )
        rows = {
            split: [
                {"path": f"{split}/CE", "domain": "CE"},
                {"path": f"{split}/ENDO", "domain": "ENDO"},
            ]
            for split in ("train", "validation", "test")
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in rows:
                views = 4 if split == "train" else 1
                np.save(
                    root / f"{split}.npy",
                    np.arange(2 * views * 768 * 16 * 16, dtype=np.float32).reshape(
                        2, views, 768, 16, 16
                    )
                    % 7,
                )
                a = np.load(root / f"{split}.npy").astype(np.float16)
                np.save(root / f"{split}.npy", a)
            manifest = {
                "format": "cycle_latents_v1",
                "contract": encoding_contract(config, rows),
                "splits": rows,
            }
            write_json(root / "manifest.json", manifest)
            with (
                patch("src.data.cycle_latents.cache_directory", return_value=root),
                patch(
                    "src.data.cycle_latents.selected_records", return_value=(rows, {})
                ),
            ):
                cache = LatentCache(config)
                first = cache.training_batch(42, 0, 0, 2)
                cache.training_batch(42, 10, 5, 2)
                for x, y in zip(first, cache.training_batch(42, 0, 0, 2)):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                with self.assertRaises(ValueError):
                    cache.tensor("validation", [0], [1])
                cache.close()
                with patch(
                    "src.data.cycle_latents.encoding_contract",
                    return_value={"wrong": True},
                ):
                    with self.assertRaises(ValueError):
                        LatentCache(config)

    def test_production_config_preserves_existing_decoder(self):
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/cyclediff_gastronet.yaml"
        )
        validate_cycle_config(config)
        bad = copy.deepcopy(config)
        bad["generator"]["affine_free_norm"] = False
        with self.assertRaises(ValueError):
            validate_cycle_config(bad)
        self.assertNotIn(
            "decoder_checkpoint",
            load_settings(
                PROJECT_ROOT / "configs/experiments/gastronet_reconstruction.yaml"
            )["generator"],
        )


if __name__ == "__main__":
    unittest.main()
