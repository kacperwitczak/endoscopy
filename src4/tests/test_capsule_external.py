import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from PIL import Image
from torch import nn

from benchamarks.shared.manifest import write_manifest
from src4.capsule_external import DEFAULT_CONFIG, FIRST_FASTCUT, apply_unet_sampling, classification_scores, run
from src4.capsule_external_data import AIIMS_COUNTS, CLASSES, TEST_CLASSES
from src4.fastcut_grid import VARIANTS
from src4.paths import SRC4


FOLDERS = (
    "Normal clean mucosa", "Pylorus", "Ileocecal valve", "Angiectasia", "Blood - fresh",
    "Erosion", "Erythema", "Foreign body", "Lymphangiectasia", "Reduced mucosal view", "Ulcer",
    "Ampulla of vater", "Blood - hematin", "Polyp",
)


def make_image(path, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (index, 2 * index, 3 * index)).save(path)


def fixture(root):
    rows = []
    for group in range(7):
        for index, folder in enumerate(FOLDERS):
            if folder in {"Ulcer", "Polyp"} and group != 0:
                continue
            name = f"{group:016x}_{index}.jpg"
            image = root / "kvasir" / folder / name
            make_image(image, index)
            group_id = f"recording_{group}"
            rows.append({"sample_id": f"kvasir/{folder}/{name}", "group_id": group_id,
                         "study_id": group_id, "dataset": "kvasir_capsule", "domain": "capsule",
                         "image": str(image), "mask": "", "anatomy": "", "split": "expert_train"})
    duplicated = Path(rows[-1]["image"]).name
    duplicate_image = root / "kvasir" / "Normal clean mucosa" / duplicated
    make_image(duplicate_image, 1)
    rows.append({**rows[-1], "sample_id": f"kvasir/normal/{duplicated}", "image": str(duplicate_image)})
    manifest = root / "manifest.csv"
    write_manifest(manifest, rows)
    aiims = root / "aiims"
    for index, label in enumerate(AIIMS_COUNTS):
        make_image(aiims / label.replace("_", " ").title() / f"{index}.jpg", index)
    return manifest, aiims, Path(duplicated).stem


class CapsuleExternalTest(unittest.TestCase):
    def test_ddim_override_applies_only_to_a_named_unet(self):
        restorers = {"a": {"method": "unet", "sampling_steps": 40}, "b": {"method": "fastcut"}}
        apply_unet_sampling(restorers, [("a", "0.25", "20")])
        self.assertEqual(restorers["a"]["sampling_steps"], 20)
        self.assertEqual(restorers["a"]["img2img_strength"], 0.25)
        with self.assertRaises(ValueError):
            apply_unet_sampling(restorers, [("b", "0.25", "20")])

    def test_outside_predictions_count_as_errors(self):
        labels = ["normal", "polyp"]
        truth = [CLASSES.index(label) for label in labels]
        scores = classification_scores(truth, [truth[0], CLASSES.index("pylorus")], labels)
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertEqual(scores["balanced_accuracy"], 0.5)
        self.assertEqual(scores["confusion_matrix"], [[1, 0, 0], [0, 0, 1]])
        self.assertEqual(scores["per_class"]["polyp"]["recall"], 0)

    def test_grouped_external_run_and_paired_test_matrix(self):
        torch.set_num_threads(1)
        outputs = SRC4 / "outputs"
        outputs.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=outputs) as directory:
            root = Path(directory)
            manifest, aiims, duplicated = fixture(root)
            config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            config.update(device="cpu", image_size=32)
            config["training"].update(epochs=3, patience=1, lr=0, num_workers=0, amp=False)
            variants = (*VARIANTS, FIRST_FASTCUT)
            checkpoints = {variant: {"path": f"{variant}.pt"} for variant in variants}
            tiny_model = lambda *_args, **_kwargs: nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, len(CLASSES)),
            )

            def identity_translation(rows, *_args):
                return [dict(row) for row in rows]

            with (
                patch("src4.capsule_external_data.AIIMS_COUNTS", dict.fromkeys(AIIMS_COUNTS, 1)),
                patch("src4.capsule_external.fastcut_checkpoints", return_value=checkpoints) as selected,
                patch("src4.capsule_external.build_model", side_effect=tiny_model),
                patch("src4.capsule_external.translate_rows", side_effect=identity_translation) as translate,
            ):
                report_path = run(manifest, aiims, root, root / "benchmark", config,
                                  first_fastcut=root / "first.pt")
                previous = json.loads(report_path.read_text(encoding="utf-8"))
                winner = "fastcut_256_weak"
                del previous["by_seed"]["42"][winner]
                previous["restorers"][FIRST_FASTCUT]["sha256"] = "first-checkpoint"
                report_path.write_text(json.dumps(previous), encoding="utf-8")
                selected.return_value = {
                    FIRST_FASTCUT: previous["restorers"][FIRST_FASTCUT], winner: checkpoints[winner],
                }
                translate.reset_mock()
                continuation = run(manifest, aiims, root, root / "continuation", config,
                                   first_fastcut=root / "first.pt", grid_variants=[winner],
                                   reuse_from=report_path.parent)
                translate.assert_called_once()
                self.assertEqual(translate.call_args.args[1].name, f"{winner}.pt")

            report = previous
            continued = json.loads(continuation.read_text(encoding="utf-8"))
            self.assertEqual(set(continued["summary"]), {"native", FIRST_FASTCUT, winner})
            self.assertEqual(continued["reused_variants"], {"42": ["native", FIRST_FASTCUT]})
            self.assertEqual(continued["by_seed"]["42"]["native"], previous["by_seed"]["42"]["native"])
            self.assertFalse((continuation.parent / "seed_42/native").exists())
            splits = report["splits"]
            self.assertEqual(report["status"], "complete")
            self.assertEqual(set(splits["train"]["class_counts"]), set(CLASSES))
            self.assertEqual(report["excluded_ambiguous_kvasir_frames"], [duplicated])
            self.assertEqual(set(splits["test"]["class_counts"]), set(TEST_CLASSES))
            self.assertFalse(set(splits["train"]["recordings"]) & set(splits["validation"]["recordings"]))
            self.assertIn("recording_0", splits["train"]["recordings"])
            native = report["by_seed"]["42"]["native"]
            selection_classes = [label for label in TEST_CLASSES if label not in {"ulcer", "polyp"}]
            self.assertEqual(native["selection_classes"], selection_classes)
            self.assertEqual(native["validation"]["class_order"], selection_classes)
            self.assertEqual(native["validation"]["per_class"]["normal"]["support"],
                             splits["validation"]["class_counts"]["normal"])
            self.assertEqual(native["selected_epoch"], 1)
            self.assertEqual(native["epochs_run"], 2)
            self.assertEqual(native["test_original"]["class_order"], list(TEST_CLASSES))
            self.assertEqual(native["test_original"]["worms_diagnostic"]["frames"], 1)

            work = report_path.parent / "seed_42"
            baseline = json.loads((work / "native/test_original.json").read_text())
            self.assertEqual(set(report["summary"]), {"native", *variants})
            for variant in variants:
                for view in ("test_original", "test_translated", "native_on_translated"):
                    predictions = json.loads((work / variant / f"{view}.json").read_text())
                    self.assertEqual(predictions, baseline)
                    self.assertTrue(all(row["predicted"] in CLASSES for row in predictions))
                    self.assertTrue(all(len(row["probabilities"]) == 14 for row in predictions))
                self.assertEqual(report["summary"][variant]["delta_full_pipeline"]["mcc"]["mean"], 0.0)
