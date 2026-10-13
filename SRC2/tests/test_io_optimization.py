import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import load_rgb
from src.utils.checkpoints import read_checkpoint


class IOOptimizationTests(unittest.TestCase):
    def test_checked_decode_reads_once_and_preserves_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rgb.png"
            Image.new("RGB", (32, 20), (12, 45, 67)).save(path)
            data = path.read_bytes()
            expected = np.array(load_rgb(path))
            with patch.object(Path, "read_bytes", return_value=data) as read:
                actual = load_rgb(path, hashlib.sha256(data).hexdigest())
                self.assertEqual(read.call_count, 1)
            np.testing.assert_array_equal(np.array(actual), expected)
            with self.assertRaisesRegex(ValueError, "Image changed"):
                load_rgb(path, "0" * 64)

    def test_checkpoint_reader_supports_mmap_and_legacy_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            for modern in (True, False):
                path = Path(temporary) / f"checkpoint_{modern}.pt"
                expected = {"weight": torch.arange(8), "metadata": "retained"}
                torch.save(expected, path, _use_new_zipfile_serialization=modern)
                actual = read_checkpoint(path)
                torch.testing.assert_close(actual["weight"], expected["weight"])
                self.assertEqual(actual["metadata"], expected["metadata"])
