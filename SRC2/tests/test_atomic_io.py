import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.utils.config import load_settings, write_json, write_yaml


def windows_lock(code):
    error = PermissionError("Windows file is temporarily locked")
    error.winerror = code
    return error


class AtomicMetadataTests(unittest.TestCase):
    def test_transient_windows_locks_retry_without_modifying_old_file(self):
        for code in (5, 32, 33):
            with (
                self.subTest(winerror=code),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "progress.json"
                write_json(path, {"rows": 3008})
                old_tmp = path.with_suffix(".json.tmp")
                old_tmp.write_text("stale file", encoding="utf-8")
                replace = os.replace
                calls = []

                def locked(source, target):
                    calls.append(source)
                    if len(calls) < 3:
                        self.assertEqual(json.loads(path.read_text()), {"rows": 3008})
                        raise windows_lock(code)
                    replace(source, target)

                with (
                    patch("src.utils.atomic_io.os.replace", side_effect=locked),
                    patch("src.utils.atomic_io.time.sleep") as sleep,
                ):
                    write_json(path, {"rows": 3040, "label": "śluzówka"})
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["rows"], 3040
                )
                self.assertEqual(len(calls), 3)
                self.assertEqual(sleep.call_count, 2)
                self.assertNotEqual(calls[0], old_tmp)
                self.assertEqual(old_tmp.read_text(), "stale file")
                self.assertFalse(list(Path(directory).glob(".progress.json.*.tmp")))

    def test_permanent_lock_preserves_previous_progress_and_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            write_json(path, {"rows": 3008})
            with (
                patch(
                    "src.utils.atomic_io.os.replace", side_effect=windows_lock(5)
                ) as replace,
                patch("src.utils.atomic_io.time.sleep") as sleep,
            ):
                with self.assertRaises(PermissionError):
                    write_json(path, {"rows": 3040})
            self.assertEqual(replace.call_count, 8)
            self.assertEqual(sleep.call_count, 7)
            self.assertEqual(json.loads(path.read_text()), {"rows": 3008})
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_unrelated_error_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "src.utils.atomic_io.os.replace", side_effect=OSError("disk failed")
                ) as replace,
                patch("src.utils.atomic_io.time.sleep") as sleep,
            ):
                with self.assertRaises(OSError):
                    write_json(Path(directory) / "progress.json", {})
            replace.assert_called_once()
            sleep.assert_not_called()

    def test_yaml_also_uses_atomic_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            replace = os.replace
            attempts = []

            def locked(source, target):
                attempts.append(source)
                if len(attempts) == 1:
                    raise windows_lock(32)
                replace(source, target)

            with (
                patch("src.utils.atomic_io.os.replace", side_effect=locked),
                patch("src.utils.atomic_io.time.sleep"),
            ):
                write_yaml(path, {"batch_size": 2})
            self.assertEqual(load_settings(path), {"batch_size": 2})


if __name__ == "__main__":
    unittest.main()
