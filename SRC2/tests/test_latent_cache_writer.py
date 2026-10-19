import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.data.cycle_latents import prepare_latents
from src.data.latent_cache_writer import LatentWriter, read_row, recoverable_rows
from src.utils.config import PROJECT_ROOT, load_settings


class LatentCacheWriterTests(unittest.TestCase):
    def test_sequential_resume_rewrites_only_uncommitted_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.partial.npy"
            shape = (4, 2, 3, 2, 2)
            row = np.ones(shape[1:], dtype=np.float16)
            writer = LatentWriter(path, shape)
            writer.append(row)
            writer.sync()
            writer.append(row * 99)  # Not committed to progress before interruption.
            writer.close()
            writer = LatentWriter(path, shape, completed=1)
            for index in range(1, 4):
                writer.append(row * (index + 1))
            writer.finish()
            writer.close()
            actual = np.load(path, allow_pickle=False)
            np.testing.assert_array_equal(
                actual, np.stack([row * i for i in range(1, 5)])
            )
            with self.assertRaises(ValueError):
                LatentWriter(path, (5, *shape[1:]), completed=1)

    def test_legacy_recovery_detects_unwritten_view_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.partial.npy"
            shape = (4, 2, 3, 2, 2)
            a = np.ones(shape, dtype=np.float16)
            a[2, 1] = 0  # Complete row required, not only one encoded orientation.
            np.save(path, a)
            self.assertEqual(recoverable_rows(path, shape, block_rows=3), 2)
            np.testing.assert_array_equal(read_row(path, shape, 1), a[1])
            a[2] = 1
            a[3, 0, 0, 0, 0] = np.nan
            np.save(path, a)
            self.assertEqual(recoverable_rows(path, shape), 3)
            with path.open("r+b") as stream:
                stream.truncate(path.stat().st_size - a[0].nbytes - 2)
            self.assertEqual(recoverable_rows(path, shape), 2)

    def test_prepare_resumes_completed_train_without_encoding_it_again(self):
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/cyclediff_gastronet.yaml"
        )
        config["device"] = "cpu"
        records = {
            split: [
                {"path": f"{split}/{domain}", "domain": domain}
                for domain in ("CE", "ENDO")
            ]
            for split in ("train", "validation", "test")
        }
        calls = []

        def encode(foundation, rgb, index, views, settings):
            calls.append(index)
            return np.full((views, 768, 16, 16), index + 1, dtype=np.float16)

        def interrupted(*args):
            if args[2] == 2:
                raise KeyboardInterrupt
            return encode(*args)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "src.data.cycle_latents.cache_directory",
                return_value=Path(directory),
            ),
            patch(
                "src.data.cycle_latents.selected_records",
                return_value=(records, {}),
            ),
            patch("src.data.cycle_latents.freeze_foundation", return_value=MagicMock()),
            patch(
                "src.data.cycle_latents.ReconstructionCache",
                return_value=MagicMock(),
            ),
        ):
            with patch("src.data.cycle_latents._encode_views", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    prepare_latents(config)
            train = Path(directory) / "train.npy"
            mtime = train.stat().st_mtime_ns
            calls.clear()
            with patch("src.data.cycle_latents._encode_views", side_effect=encode):
                prepare_latents(config)
                self.assertEqual(calls, [2, 3, 4, 5])
                self.assertEqual(train.stat().st_mtime_ns, mtime)
                calls.clear()
                prepare_latents(config)
                self.assertEqual(calls, [])

    def test_legacy_requires_explicit_recovery_and_checks_encoded_anchors(self):
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/cyclediff_gastronet.yaml"
        )
        config["device"] = "cpu"
        records = {
            s: [{"path": f"{s}/{d}", "domain": d} for d in ("CE", "ENDO")]
            for s in ("train", "validation", "test")
        }

        def encode(foundation, rgb, index, views, settings):
            return np.full((views, 768, 16, 16), index + 1, dtype=np.float16)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "src.data.cycle_latents.cache_directory",
                return_value=Path(directory),
            ),
            patch(
                "src.data.cycle_latents.selected_records",
                return_value=(records, {}),
            ),
            patch("src.data.cycle_latents.freeze_foundation", return_value=MagicMock()),
            patch(
                "src.data.cycle_latents.ReconstructionCache",
                return_value=MagicMock(),
            ),
            patch("src.data.cycle_latents._encode_views", side_effect=encode),
        ):
            path = Path(directory) / "train.partial.npy"
            data = np.stack([encode(None, None, i, 4, config) for i in range(2)])
            data[1] = 99  # Full-sized, finite cache can still be from wrong weights.
            np.save(path, data)
            mtime = path.stat().st_mtime_ns
            with self.assertRaises(FileExistsError):
                prepare_latents(config)
            with self.assertRaisesRegex(ValueError, "anchor differs"):
                prepare_latents(config, recover_partial=True)
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            self.assertFalse((Path(directory) / "build_progress.json").exists())
            data[1] = 0  # Genuine interrupted file: first row valid, second unwritten.
            np.save(path, data)
            prepare_latents(config, recover_partial=True)
            np.testing.assert_array_equal(
                np.load(Path(directory) / "train.npy"),
                np.stack([encode(None, None, i, 4, config) for i in range(2)]),
            )


if __name__ == "__main__":
    unittest.main()
