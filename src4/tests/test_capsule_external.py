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
from src4.capsule_classifier import build_model, model_spec
from src4.capsule_cv2024_data import cv2024_development
from src4.capsule_external import (
    DEFAULT_CONFIG, FIRST_FASTCUT, Frames, apply_unet_sampling, balanced_recording_sampler,
    cap_evaluation_normal, classification_scores, run,
)
from src4.capsule_external_data import AIIMS_COUNTS, CLASSES, TEST_CLASSES
from src4.capsule_translation_cache import entry_path, input_digest, translated_rows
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
    def test_evaluation_cap_keeps_all_pathologies_and_is_deterministic(self):
        labels = ["normal"] * 8 + ["erosion"] * 2 + ["ulcer"] * 3 + ["worms"]
        rows = [dict(sample_id=str(index), anatomy=label,
                     split="diagnostic" if label == "worms" else "test")
                for index, label in enumerate(labels)]
        capped = cap_evaluation_normal(rows, 42)
        self.assertEqual(sum(row["anatomy"] == "normal" for row in capped), 3)
        self.assertEqual([row for row in capped if row["anatomy"] != "normal"], rows[8:])
        self.assertEqual({row["sample_id"] for row in capped},
                         {row["sample_id"] for row in cap_evaluation_normal(rows[::-1], 42)})

    def test_mixed_training_preserves_labels_and_uses_both_views(self):
        with tempfile.TemporaryDirectory(dir=SRC4 / "outputs") as directory:
            original = Path(directory) / "original.png"
            translated = Path(directory) / "translated.png"
            make_image(original, 10)
            make_image(translated, 50)
            rows = [{"image": str(original), "anatomy": "pathology"}]
            labels = ("normal", "pathology")
            dataset = Frames(rows, 32, labels, augment=False, translated_images=(str(translated),),
                             mix_probability=0.25)
            self.assertEqual(len(dataset), 1)
            torch.manual_seed(42)
            examples = [dataset[0] for _ in range(32)]
            self.assertEqual({label for _, label in examples}, {1})
            self.assertEqual(len({pixels[0, 0, 0].item() for pixels, _ in examples}), 2)
            full = Frames(rows, 32, labels, augment=False, translated_images=(str(translated),),
                          mix_probability=1.0)
            expected = Frames([dict(rows[0], image=str(translated))], 32, labels, augment=False)[0]
            for _ in range(4):
                pixels, label = full[0]
                torch.testing.assert_close(pixels, expected[0], rtol=0, atol=0)
                self.assertEqual(label, expected[1])

    def test_translation_cache_reuses_frames_across_classifier_labels(self):
        with tempfile.TemporaryDirectory(dir=SRC4 / "outputs") as directory:
            root = Path(directory)
            source = root / "original.png"
            make_image(source, 1)
            rows = [{"sample_id": "frame", "anatomy": "ulcer", "image": str(source)}]
            signature = {"input_sha256": input_digest(rows), "checkpoint": "unet", "steps": 10}
            entry = entry_path(root / "cache", signature)

            def translate(destination):
                path = destination / "00000.png"
                make_image(path, 2)
                return [dict(rows[0], image=str(path))]

            with translated_rows(root, "unet", rows, translate, entry=entry, signature=signature) as generated:
                output = Path(generated[0]["image"])
            self.assertTrue(output.is_file())
            binary = [dict(rows[0], anatomy="pathology")]
            with translated_rows(root, "unet", binary, None, entry=entry,
                                 signature=signature, cache_only=True) as cached:
                self.assertEqual(cached, [dict(binary[0], image=str(output))])
            changed = {**signature, "steps": 40}
            with self.assertRaises(FileNotFoundError):
                with translated_rows(root, "unet", rows, None, entry=entry_path(entry.parent, changed),
                                     signature=changed, cache_only=True):
                    self.fail("An incompatible cache must not be used")
            output.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "incomplete cached translation"):
                with translated_rows(root, "unet", rows, None, entry=entry, signature=signature, cache_only=True):
                    self.fail("A partial cached frame must not be used")

    def test_cv2024_rebuild_caps_normal_and_keeps_source_holdouts_intact(self):
        with tempfile.TemporaryDirectory(dir=SRC4 / "outputs") as directory:
            root = Path(directory)
            for split, label, source, name, pixel in (
                ("training", "Normal", "KVASIR", "0123456789abcdef_1.jpg", 1),
                ("validation", "Normal", "KVASIR", "0123456789abcdef_1.jpg", 1),
                ("training", "Normal", "SEE-AI", "image00001.jpg", 2),
                ("validation", "Erosion", "SEE-AI", "image00002.jpg", 3),
                ("training", "Polyp", "KID", "polypoid1.jpg", 4),
                ("validation", "Ulcer", "AIIMS", "ulcer1_1.jpg", 5),
                ("training", "Bleeding", "SEE-AI", "image00003.jpg", 6),
            ):
                make_image(root / split / label / source / name, pixel)
            test_image = root / "test.jpg"
            make_image(test_image, 6)
            train, validation, removed = cv2024_development(
                root, [{"image": test_image}], 42, validation_groups=set(), cap_normal=True,
            )
            self.assertEqual(sorted(row["anatomy"] for row in train), ["erosion", "normal"])
            self.assertEqual([row["dataset"] for row in validation], ["KID"])
            self.assertEqual(removed, {"aiims_training_source": 1, "identical_to_aiims_test": 1,
                                       "duplicate_frames": 1, "normal_training_cap": 1})

    def test_efficientnet_can_reload_the_benchmark_head_without_pretrained_weights(self):
        spec = model_spec({"task": "anatomy",
                           "model": {"architecture": "efficientnet_b0", "weights": "IMAGENET1K_V1"}})
        original = build_model({**spec, "weights": None}, 7)
        restored = build_model(spec, 7, initialize=False)
        restored.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(restored.classifier[1].out_features, 7)

    def test_balanced_sampling_equalizes_classes_and_their_recordings(self):
        rows = [{"anatomy": label, "group_id": recording}
                for label, recording, count in (("normal", "a", 9), ("normal", "b", 3), ("ulcer", "c", 2))
                for _ in range(count)]
        sampler = balanced_recording_sampler(rows, 42)
        sums = [sampler.weights[start:stop].sum().item() for start, stop in ((0, 9), (9, 12), (12, 14))]
        torch.testing.assert_close(torch.tensor(sums), torch.tensor([0.5, 0.5, 1.0]))
        self.assertEqual(len(sampler), len(rows))
        self.assertEqual(list(sampler), list(balanced_recording_sampler(rows, 42)))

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

    def test_binary_native_run_preserves_subtypes_and_scores_pathology(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=SRC4 / "outputs") as directory:
            root = Path(directory)
            manifest, aiims, _ = fixture(root)
            config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            config.update(device="cpu", image_size=32)
            config["training"].update(epochs=1, num_workers=0, amp=False)
            model = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, 2))
            with (
                patch("src4.capsule_external_data.AIIMS_COUNTS", dict.fromkeys(AIIMS_COUNTS, 1)),
                patch("src4.capsule_external.build_model", return_value=model) as build,
                patch("src4.capsule_external.translate_rows") as translate,
            ):
                path = run(manifest, aiims, None, root / "binary", config, native_only=True, binary=True)
            build.assert_called_once()
            self.assertEqual(build.call_args.args[1], 2)
            translate.assert_not_called()
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(report["splits"]["test"]["class_counts"], {"normal": 1, "pathology": 8})
            run_scores = report["by_seed"]["42"]["native"]
            self.assertEqual(run_scores["selection"], "average_precision")
            decision = json.loads((path.parent / "seed_42/native/decision.json").read_text(encoding="utf-8"))
            self.assertEqual(run_scores["decision_threshold"], decision["threshold"])
            predictions = json.loads((path.parent / "seed_42/native/test_original.json").read_text(encoding="utf-8"))
            self.assertTrue(all(
                (record["predicted"] == "pathology") == (record["probabilities"][1] >= decision["threshold"])
                for record in predictions
            ))
            scores = report["by_seed"]["42"]["native"]["test_original"]
            self.assertEqual(scores["prediction_order"], ["normal", "pathology"])
            self.assertEqual([sum(row) for row in scores["confusion_matrix"]], [1, 8])
            self.assertEqual(set(scores["pathology_by_source_label"]), set(TEST_CLASSES) - {"normal"})
            self.assertEqual(scores["worms_diagnostic"]["frames"], 1)
            self.assertGreaterEqual(scores["average_precision"], 0)
            self.assertLessEqual(scores["roc_auc"], 1)
            self.assertGreaterEqual(scores["log_loss"], 0)
            self.assertEqual(scores["tp"] + scores["fn"], 8)
            self.assertEqual(scores["tn"] + scores["fp"], 1)
            splits = json.loads((path.parent / "splits.json").read_text(encoding="utf-8"))
            source_labels = {row["source_label"] for row in splits["train"]}
            self.assertIn("blood_hematin", source_labels)
            self.assertFalse(source_labels & {"pylorus", "ileocecal_valve", "reduced_view", "ampulla_of_vater"})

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
            tiny_model = lambda _spec, class_count, **_kwargs: nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, class_count),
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
                selected.return_value = {winner: checkpoints[winner]}
                excluded = run(manifest, aiims, root, root / "no_normal", config, exclude_normal=True)
                balanced_config = {**config, "training": {**config["training"], "sampling": "balanced_recordings"}}
                shared = run(manifest, aiims, root, root / "shared", balanced_config, exclude_normal=True,
                             shared_classes_only=True)
                translate.reset_mock()
                mixed = run(manifest, aiims, root, root / "mixed", config,
                            mix_probability=0.25, translate_train_only=True)
                translate.assert_called_once()
                self.assertEqual({row["split"] for row in translate.call_args.args[0]}, {"train"})
                mixed_both_views = run(manifest, aiims, root, root / "mixed_both_views", config,
                                       mix_probability=0.25, mixed_translated_test=True)
                full_from_mixture = run(manifest, aiims, root, root / "full_from_mixture", config,
                                        reuse_from=mixed_both_views.parent, reuse_native_only=True)
                paired = run(manifest, aiims, root, root / "paired", config, paired_views=True)

            paired_report = json.loads(paired.read_text(encoding="utf-8"))
            self.assertTrue(paired_report["paired_views"])
            paired_scores = paired_report["by_seed"]["42"][winner]
            self.assertEqual(paired_scores["test_original"], paired_scores["test_paired"])
            self.assertIn("test_paired", paired_report["summary"][winner])

            mixed_report = json.loads(mixed.read_text(encoding="utf-8"))
            self.assertEqual(mixed_report["translation_split"], "train")
            self.assertEqual(set(mixed_report["summary"][winner]), {"test_original", "delta_train_only"})
            both_report = json.loads(mixed_both_views.read_text(encoding="utf-8"))
            both_scores = both_report["by_seed"]["42"][winner]
            self.assertTrue(both_report["mixed_translated_test"])
            self.assertEqual(both_scores["test_original"], both_scores["test_translated"])
            self.assertEqual(both_report["by_seed"]["42"]["native"]["test_original"],
                             both_scores["native_on_translated"])
            full_report = json.loads(full_from_mixture.read_text(encoding="utf-8"))
            self.assertEqual(full_report["reused_variants"], {"42": ["native"]})
            self.assertIn("test_translated", full_report["by_seed"]["42"][winner])

            shared_report = json.loads(shared.read_text(encoding="utf-8"))
            self.assertEqual(shared_report["config"]["training"]["batch_size"], 16)
            expected_shared = set(TEST_CLASSES) - {"normal", "ulcer", "polyp"}
            self.assertEqual(set(shared_report["classes"]), expected_shared)
            self.assertEqual(set(shared_report["test_classes"]), expected_shared)
            for split in ("train", "validation", "test"):
                self.assertEqual(set(shared_report["splits"][split]["class_counts"]), expected_shared)
            self.assertEqual(shared_report["splits"]["worms_diagnostic"]["frames"], 0)

            filtered = json.loads(excluded.read_text(encoding="utf-8"))
            self.assertEqual(filtered["config"]["training"]["batch_size"], 64)
            self.assertEqual(filtered["protocol"], "kvasir13_aiims8")
            self.assertNotIn("normal", filtered["probability_class_order"])
            for split in ("train", "validation", "test"):
                self.assertNotIn("normal", filtered["splits"][split]["class_counts"])
            translated = json.loads((excluded.parent / "seed_42" / winner / "test_translated.json").read_text())
            self.assertTrue(all(row["truth"] != "normal" and row["predicted"] != "normal" for row in translated))
            self.assertTrue(all(len(row["probabilities"]) == 13 for row in translated))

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
