import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.utils.config import PROJECT_ROOT, digest, load_settings, write_yaml


class ConfigTests(unittest.TestCase):
    def test_yaml_roundtrip_preserves_resume_values_and_digest(self):
        config = {
            "model": "fastcut",
            "device": "cuda:0",
            "batch_size": 4,
            "preprocessing": {"horizontal_flip": False},
            "losses": {"lambda_edge": 1.0, "lambda_identity": 1.0},
            "optional": None,
            "seeds": [42, 123, 2026],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            write_yaml(path, config)
            self.assertEqual(load_settings(path), config)
            self.assertEqual(digest(load_settings(path)), digest(config))
            self.assertIs(
                load_settings(path)["preprocessing"]["horizontal_flip"], False
            )

    def test_json_configs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text('{"model": "fastcut"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "yaml or .yml"):
                load_settings(path)

    def test_comments_bom_and_yml_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yml"
            path.write_text(
                "# config\nbatch_size: 4\nlosses:\n  lambda_edge: 0.1\n",
                encoding="utf-8-sig",
            )
            self.assertEqual(
                load_settings(path), {"batch_size": 4, "losses": {"lambda_edge": 0.1}}
            )

    def test_unsafe_yaml_and_non_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("!!python/object/apply:builtins.str [42]", encoding="utf-8")
            with self.assertRaises(yaml.YAMLError):
                load_settings(path)
            for text in ("", "[1, 2]", "42"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "mapping"):
                    load_settings(path)

    def test_train_cli_passes_yaml_config_without_starting_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            config = {"model": "fastcut", "losses": {"lambda_edge": 1}}
            write_yaml(path, config)
            with patch("src.training.trainer.train", return_value=Path(tmp)) as train:
                with (
                    patch.object(sys, "argv", ["train.py", "--config", str(path)]),
                    patch("builtins.print"),
                ):
                    runpy.run_path(
                        str(PROJECT_ROOT / "scripts/train.py"), run_name="__main__"
                    )
                train.assert_called_once_with(config, None)
