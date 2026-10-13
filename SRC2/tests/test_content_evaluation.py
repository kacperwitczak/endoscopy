import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.content import evaluate_generated
from src.utils.config import PROJECT_ROOT
from src.utils.files import file_hash


class ContentEvaluationTests(unittest.TestCase):
    def test_identity_mapping_and_changed_image_detection(self):
        workspace = PROJECT_ROOT / "outputs/test_tmp"
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workspace) as tmp:
            root = Path(tmp)
            source, generated = root / "input.png", root / "output.png"
            pixels = np.random.default_rng(42).integers(
                0, 256, (32, 32, 3), dtype=np.uint8
            )
            Image.fromarray(pixels).save(source)
            Image.fromarray(pixels).save(generated)
            mapping = root / "mapping.json"
            mapping.write_text(
                json.dumps(
                    {
                        "preprocessing": {"size": 32, "crop_black_border": False},
                        "records": [
                            {
                                "path": str(source),
                                "generated_path": str(generated),
                                "input_sha256": file_hash(source),
                                "output_sha256": file_hash(generated),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            result = evaluate_generated(mapping, root / "metrics")
            self.assertEqual(result["count"], 1)
            self.assertEqual(result["metrics"]["ssim"], 1)
            self.assertEqual(result["metrics"]["pixel_l1"], 0)
            self.assertTrue((root / "metrics/per_image.csv").is_file())
            Image.fromarray(np.zeros_like(pixels)).save(generated)
            with self.assertRaisesRegex(ValueError, "Image changed"):
                evaluate_generated(mapping, root / "metrics")
