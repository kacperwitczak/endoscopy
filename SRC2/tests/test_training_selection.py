import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.training_selection import apply_train_selection
from src.utils.files import file_hash


class FixedSelectionTests(unittest.TestCase):
    def test_selection_and_integrity(self):
        rows = [
            {"path": "normal1", "domain": "CE", "label": "normal"},
            {"path": "normal2", "domain": "CE", "label": "normal"},
            {"path": "rare", "domain": "CE", "label": "rare"},
            {"path": "endo", "domain": "ENDO", "label": "normal"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/protocol").mkdir(parents=True)
            source = root / "splits.json"
            original = json.dumps({"splits": {"train": rows}})
            source.write_text(original)
            settings = {"path": "data/protocol/selection.json", "caps": {"normal": 1}}
            config = {"splits": "splits.json", "train_selection": settings}
            selection = {
                "format": "diverse_reconstruction_train_v1",
                "source_splits_sha256": file_hash(source),
                "settings": settings,
                "selected_paths": ["normal1", "rare", "endo"],
                "class_counts": [],
            }
            target = root / settings["path"]
            target.write_text(json.dumps(selection))
            with patch("src.data.training_selection.PROJECT_ROOT", root):
                selected, info = apply_train_selection(rows, config)
                self.assertEqual(
                    [r["path"] for r in selected], selection["selected_paths"]
                )
                self.assertEqual(len(rows), 4)
                self.assertEqual(info["sha256"], file_hash(target))
                source.write_text("different source split")
                with self.assertRaisesRegex(ValueError, "source split"):
                    apply_train_selection(rows, config)
                source.write_text(original)
                selection["selected_paths"].remove("endo")
                target.write_text(json.dumps(selection))
                with self.assertRaisesRegex(ValueError, "retain uncapped"):
                    apply_train_selection(rows, config)

    def test_missing_selection_is_not_generated_and_legacy_is_preserved(self):
        rows = [{"path": "image"}]
        self.assertEqual(apply_train_selection(rows, {}), (rows, None))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.data.training_selection.PROJECT_ROOT", root):
                with self.assertRaises(FileNotFoundError):
                    apply_train_selection(
                        rows,
                        {"train_selection": {"path": "data/protocol/missing.json"}},
                    )
                self.assertFalse((root / "data/protocol/missing.json").exists())
