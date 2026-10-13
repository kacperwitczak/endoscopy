import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.audit import inspect_record, scan
from src.data.datasets import UnpairedDataset
from src.data.preprocessing import (
    PreprocessConfig,
    field_bbox,
    load_rgb,
    normalize,
    preprocess,
    transform_mask,
)
from src.data.splits import grouped_split, validate_splits


class DataTests(unittest.TestCase):
    def test_rgb_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "red.png"
            Image.new("RGB", (80, 40), (255, 0, 0)).save(path)
            image = load_rgb(path)
            self.assertEqual(image.getpixel((10, 10)), (255, 0, 0))
            output, geom = preprocess(image)
            array = normalize(output)
            self.assertEqual(array.shape, (3, 256, 256))
            self.assertEqual(array.dtype, np.float32)
            self.assertTrue(np.isfinite(array).all())
            self.assertEqual(array[:, 128, 128].tolist(), [1, -1, -1])
            self.assertEqual(geom["resized"], (256, 128))
            self.assertGreaterEqual(array.min(), -1)
            self.assertLessEqual(array.max(), 1)

    def test_grayscale_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gray.png"
            Image.new("L", (20, 20), 90).save(path)
            self.assertEqual(load_rgb(path).mode, "RGB")

    def test_border_and_mask_geometry(self):
        image = Image.new("RGB", (100, 80))
        image.paste((255, 0, 0), (10, 10, 90, 70))
        self.assertEqual(field_bbox(image), (10, 10, 90, 70))
        mask = Image.new("L", image.size)
        mask.paste(3, (10, 10, 90, 70))
        config = PreprocessConfig(
            size=32,
            crop_black_border=True,
            horizontal_flip=True,
            max_crop_fraction=0.05,
        )
        output, geom = preprocess(image, config, True, random.Random(42))
        transformed = transform_mask(mask, geom)
        self.assertEqual(output.size, transformed.size)
        self.assertEqual(set(np.unique(transformed)), {0, 3})
        self.assertTrue(
            np.array_equal(np.asarray(output)[:, :, 0] > 0, np.asarray(transformed) > 0)
        )

    def test_black_image_retained(self):
        self.assertEqual(field_bbox(Image.new("RGB", (10, 20))), (0, 0, 10, 20))

    def test_validation_deterministic(self):
        image = Image.fromarray(
            np.random.default_rng(2).integers(0, 256, (70, 100, 3), dtype=np.uint8)
        )
        config = PreprocessConfig(horizontal_flip=True, max_crop_fraction=0.1)
        a, _ = preprocess(image, config, training=False)
        b, _ = preprocess(image, config, training=False)
        self.assertEqual(a.tobytes(), b.tobytes())

    def records(self):
        return [
            {
                "path": f"{d}/{i}_{j}.jpg",
                "domain": d,
                "patient_id": f"p{i}",
                "video_id": f"v{i}",
                "pixel_sha256": f"{d}-{i}-{j}",
            }
            for d in ("CE", "ENDO")
            for i in range(16)
            for j in range(3)
        ]

    def test_grouped_splits_reproducible(self):
        a = grouped_split(self.records())
        b = grouped_split(list(reversed(self.records())))
        self.assertEqual(a, b)
        self.assertTrue(validate_splits(a))
        self.assertEqual(sum(map(len, a.values())), len(self.records()))

    def test_missing_group_rejected(self):
        records = self.records()
        records[0].update(patient_id=None, video_id=None)
        with self.assertRaisesRegex(ValueError, "Missing"):
            grouped_split(records)

    def test_patient_video_and_pixel_leakage_rejected(self):
        for key in ("patient_id", "video_id", "pixel_sha256", "path"):
            a, b = dict(self.records()[0]), dict(self.records()[3])
            b[key] = a[key]
            with self.assertRaisesRegex(ValueError, "Leakage"):
                validate_splits({"train": [a], "test": [b]})

    def test_duplicates_joined(self):
        records = self.records()
        records[3]["pixel_sha256"] = records[0]["pixel_sha256"]
        self.assertTrue(validate_splits(grouped_split(records)))

    def test_patient_leakage_across_domains_rejected(self):
        a, b = dict(self.records()[0]), dict(self.records()[48])
        b["patient_id"] = a["patient_id"]
        with self.assertRaisesRegex(ValueError, "Leakage"):
            validate_splits({"train": [a], "test": [b]})

    def test_corrupt_file_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jpg"
            path.write_bytes(b"invalid JPEG")
            self.assertIsNotNone(inspect_record({"path": str(path)})["error"])

    def test_unpaired_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = []
            for d in ("CE", "ENDO"):
                path = Path(tmp) / f"{d}.png"
                Image.new("RGB", (20, 10), (255, 0, 0)).save(path)
                records.append({"path": str(path), "domain": d, "label": "example"})
            dataset = UnpairedDataset(records, as_tensor=False, training=False)
            sample = dataset[0]
            self.assertEqual(sample["A"]["image"].shape, (3, 256, 256))
            self.assertEqual(sample["B"]["domain"], "ENDO")
            with self.assertRaises(IndexError):
                dataset[len(dataset)]

    def test_uuid_is_not_video_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "lower-gi-tract/pathological-findings/polyps"
            folder.mkdir(parents=True)
            Image.new("RGB", (10, 10)).save(folder / "a-random-uuid.jpg")
            records = scan({"domains": {"ENDO": {"root": tmp, "kind": "hyperkvasir"}}})
            self.assertIsNone(records[0]["video_id"])


if __name__ == "__main__":
    unittest.main()
