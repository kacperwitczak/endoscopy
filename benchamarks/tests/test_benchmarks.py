import csv
import json
import random
import shutil
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import torch
import yaml
from PIL import Image

from ..frozen_expert import __main__ as frozen_cli
from ..training_transfer import __main__ as training_cli
from ..training_transfer.benchmark import evaluate_direction
from ..shared.cli import parse_arguments
from ..shared.manifest import FIELDS, assign_splits, audit_files, read_manifest, split_summary, validate, write_manifest
from ..shared.metrics import frame_metrics, paired_effect, summarize
from ..shared.polyp_metrics import select_threshold
from ..runner import run
from ..shared.tasks import Task
from ..shared.translators import build_translator


SUITE = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
    def test_groups_and_reproducibility(self):
        inventory = []
        for n in range(100):
            for d in ("classic", "capsule"):
                sample = f"{d}-{n}"
                inventory.append(dict(group_id=str(n), study_id=sample, sample_id=sample,
                                      dataset=d, domain=d, image=sample, mask="",
                                      anatomy="colon" if n % 2 == 0 and d == "classic" else ""))
        rows = assign_splits(inventory, 123)
        totals = Counter(r["split"] for r in rows if r["domain"] == "classic")
        self.assertEqual(sum(totals.values()), 100)
        self.assertEqual(totals["test"], 10)
        self.assertEqual(totals["translator_posttrain"], 5)
        compare = lambda result: {r["sample_id"]: r["split"] for r in result}
        random.Random(7).shuffle(inventory)
        self.assertEqual(compare(rows), compare(assign_splits(inventory, 123)))
        rows[0]["split"] = "test" if rows[1]["split"] != "test" else "expert_val"
        with self.assertRaisesRegex(ValueError, "conflicting split"):
            validate(rows)

    def test_cluster_weighting(self):
        task = Task(dict(task="segmentation", image_size=32))
        original = [dict(sample_id=str(i), group_id="x" if i < 4 else "y",
                         scores={"dice": 0.0}) for i in range(5)]
        changed = [dict(r, scores={"dice": float(r["group_id"] == "y")}) for r in original]
        result = paired_effect(task, original, changed, 10, 50)
        self.assertEqual(result["delta"]["dice"], .5)
        self.assertEqual(result["groups_for_primary"], 2)

    def test_polyp_threshold_and_study_counts(self):
        task = Task(dict(task="polyp", image_size=32))
        validation = [
            {"scores": frame_metrics(task, torch.tensor([[1 - score, score]]), truth, .5)}
            for truth, score in [(1, .9), (1, .7), (0, .8), (0, .4)]
        ]
        threshold = select_threshold(validation)
        self.assertAlmostEqual(threshold, .9)  # .7 ties on Youden's J.
        test = [
            dict(study_id=study, group_id=study, scores=frame_metrics(
                task, torch.tensor([[1 - score, score]]), truth, threshold
            ))
            for study, truth, score in [("s1", 1, .9), ("s1", 1, .7), ("s2", 1, .95), ("s2", 0, .7)]
        ]
        result = summarize(task, test)
        self.assertAlmostEqual(result["pr_auc"], 23 / 24)
        self.assertEqual(result["sensitivity"], 2 / 3)
        self.assertEqual(result["specificity"], 1.)
        self.assertEqual(result["positive_studies"], 2)
        self.assertEqual(result["per_positive_study"]["s1"]["sensitivity"], .5)


def fixture(folder):
    rows = []
    yy, xx = np.indices((37, 43))
    for domain in ("classic", "capsule"):
        for split_index, role in enumerate(("translator_train", "translator_posttrain", "translator_val",
                                            "expert_train", "expert_val", "test")):
            for i, label in enumerate(("colon", "stomach")):
                name = f"{domain}_{role}_{i}"
                rgb = np.stack(((xx * 4 + i * 30) % 255, (yy * 5 + i * 15) % 255,
                                (xx + yy + split_index + (50 if domain == "capsule" else 20)) % 255), axis=-1)
                Image.fromarray(rgb.astype(np.uint8)).save(folder / (name + ".png"))
                mask = ((xx > 10) & (xx < 25) & (yy > 4) & (yy < 22) & (i == 0))
                Image.fromarray(mask.astype(np.uint8)).save(folder / (name + "_mask.png"))
                rows.append([name, name, name, domain, domain, name + ".png",
                             name + "_mask.png" if role != "translator_train" else "",
                             label if role != "translator_train" else "", role])
    with (folder / "splits.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow([*FIELDS, "split"])
        writer.writerows(rows)


class EndToEndTests(unittest.TestCase):
    def test_polyp_transfer_uses_one_test_and_validation_thresholds(self):
        torch.set_num_threads(2)
        root = SUITE / "outputs" / ("test_" + uuid4().hex)
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        fixture(root)
        rows = read_manifest(root / "splits.csv")
        for row in rows:
            row["label"] = {"colon": "polyp", "stomach": "healthy"}.get(row["anatomy"], "")
            row["mask"] = ""
        write_manifest(root / "polyp.csv", rows)
        config = dict(manifest="polyp.csv", task="polyp", image_size=32, seeds=[8],
                      device="cpu", targets=["capsule"], translator={"kind": "identity"},
                      bootstrap_repeats=0,
                      training=dict(batch_size=2, epochs=1, steps_per_epoch=1, lr=.0001))
        path = root / "polyp.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        out = run(path, "training")
        result = json.loads((out / "results.json").read_text())["results"][0]
        evaluation = []
        test = Task(config).select(rows, "capsule", "test")
        for variant in ("native", "raw_mix", "translated_mix"):
            scores = result["scores"][variant]
            output = out / "seed_8" / f"capsule_{variant}.json"
            evaluation.append(json.loads(output.read_text()))
            history = json.loads(output.with_suffix(".validation.json").read_text())
            self.assertEqual(scores["threshold"], history[0]["threshold"])
            self.assertEqual(scores["positive_studies"], 1)
            self.assertEqual([r["sample_id"] for r in evaluation[-1]], [r["sample_id"] for r in test])
        self.assertEqual(evaluation[1], evaluation[2])

    def test_baselines_without_translator_and_configured_output(self):
        torch.set_num_threads(2)
        root = SUITE / "outputs" / ("test_" + uuid4().hex)
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        fixture(root)
        config = dict(manifest="splits.csv", task="anatomy", classes=["colon", "stomach"],
                      image_size=32, seeds=[8], device="cpu", targets=["capsule"],
                      variants=["native", "raw_mix"], output_root="organized/resnet50/scratch/baselines",
                      bootstrap_repeats=10,
                      training=dict(batch_size=2, epochs=1, steps_per_epoch=1, lr=.0001))
        path = root / "config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with patch("benchamarks.shared.experiment.build_translator", side_effect=AssertionError("translator")):
            out = run(path, "training")
        self.assertEqual(out.parent, root / config["output_root"])
        report = json.loads((out / "results.json").read_text())
        self.assertEqual(report["model"], dict(architecture="resnet50", weights=None))
        result = report["results"][0]
        self.assertEqual(set(result["scores"]), {"native", "raw_mix"})
        self.assertEqual(set(result["effects"]), {"raw_mix_minus_native"})
        self.assertIsNone(result["translator"])
        self.assertEqual({p.stem for p in out.rglob("*.pt")}, {"capsule_native", "capsule_raw_mix"})
        checkpoint = torch.load(out / "seed_8/capsule_native.pt", weights_only=True)
        self.assertEqual(checkpoint["model_spec"], report["model"])
        from ..training_transfer.benchmark import run as training_run
        from ..shared.training import train
        with patch('benchamarks.shared.experiment.train', side_effect=AssertionError('Completed variant retrained')):
            self.assertEqual(training_run(path, resume=out), out)
        (out/'seed_8/capsule_raw_mix.validation.json').unlink()
        with patch('benchamarks.shared.experiment.train', wraps=train) as called:
            training_run(path, resume=out)
            self.assertEqual(called.call_count, 1)
            self.assertEqual(called.call_args.args[-2], 'raw_mix')
        config['training']['epochs'] = 2
        path.write_text(yaml.safe_dump(config), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            training_run(path, resume=out)

    def test_invalid_variants_fail_before_training(self):
        for variants in ([], ["native", "native"], ["typo"], "native"):
            with self.subTest(variants=variants):
                experiment = Mock(config=dict(variants=variants))
                with self.assertRaisesRegex(ValueError, "variants"):
                    evaluate_direction(experiment, "classic", "capsule", [])
                experiment.train_expert.assert_not_called()
                experiment.translation.assert_not_called()

    def test_both_protocols(self):
        # Real trainable models with a one-update budget exercise checkpoint selection
        # and reuse, native-resolution evaluation and directional reference selection.
        torch.set_num_threads(2)
        for task in ("anatomy", "segmentation"):
            with self.subTest(task=task):
                root = SUITE / "outputs" / ("test_" + uuid4().hex)
                root.mkdir(parents=True)
                self.addCleanup(shutil.rmtree, root)
                fixture(root)
                rows = read_manifest(root / "splits.csv")
                self.assertEqual(len(split_summary(rows)), 12)
                write_manifest(root / "manifests" / "splits.csv", rows)
                self.assertEqual(read_manifest(root / "manifests" / "splits.csv"), rows)
                checked = audit_files(rows)
                self.assertEqual(len(checked["classic", "test"]["positive"]), 1)
                self.assertEqual(len(checked["classic", "test"]["negative"]), 1)
                config = dict(manifest="splits.csv", task=task, classes=["colon", "stomach"],
                              image_size=32, seeds=[8], device="cpu", targets=["classic", "capsule"],
                              translator={"kind": "identity"}, bootstrap_repeats=10, panel_limit=1,
                              training=dict(batch_size=2, epochs=1, steps_per_epoch=1, lr=.0001))
                path = root / "config.yaml"
                path.write_text(yaml.safe_dump(config), encoding="utf-8")
                out = run(path, "both")
                results = json.loads((out / "results.json").read_text(encoding="utf-8"))["results"]
                self.assertEqual(len(results), 4)
                self.assertEqual(len(list(out.rglob("*_native.pt"))), 2)
                if task == "segmentation":
                    self.assertEqual(len(list(out.rglob("*_panels/*.png"))), 4)
                for row in results:
                    if row["protocol"] == "training":
                        self.assertEqual(row["scores"]["translated_mix"], row["scores"]["raw_mix"])
                    else:
                        self.assertEqual(row["scores"]["raw"], row["scores"]["translated"])
                for source, dest in (("capsule", "classic"), ("classic", "capsule")):
                    lab = build_translator({"kind": "lab"}, source, dest, rows, torch.device("cpu"), root)
                    x = torch.rand(1, 3, 31, 37)
                    self.assertEqual(lab(x).shape, x.shape)

    def test_standalone_commands(self):
        torch.set_num_threads(2)
        root = SUITE / "outputs" / ("test_" + uuid4().hex)
        data = root / "data"
        data.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        fixture(data)
        for module, protocol in ((frozen_cli, "frozen"), (training_cli, "training")):
            with self.subTest(protocol=protocol), patch.object(sys, "argv", ["benchmark"]):
                default_config = parse_arguments("", module.__file__).config
                config = yaml.safe_load(default_config.read_text(encoding="utf-8"))
                self.assertEqual((default_config.parent / config["manifest"]).resolve(), SUITE / "data/splits.csv")
                folder = root / default_config.parent.name
                folder.mkdir()
                config.update(seeds=[8], device="cpu", targets=["capsule"], image_size=32,
                              translator={"kind": "identity"}, bootstrap_repeats=10,
                              training=dict(batch_size=2, epochs=1, steps_per_epoch=1, lr=.0001))
                path = folder / "experiment.yaml"
                path.write_text(yaml.safe_dump(config), encoding="utf-8")
                with patch.object(sys, "argv", ["benchmark", str(path)]):
                    module.main()
                reports = list((folder / "outputs").glob("*/results.json"))
                self.assertEqual(len(reports), 1)
                report = json.loads(reports[0].read_text(encoding="utf-8"))
                self.assertEqual(report["protocol"], protocol)
                self.assertEqual([row["protocol"] for row in report["results"]], [protocol])
                checkpoints = {p.stem for p in reports[0].parent.rglob("*.pt")}
                expected = ({"classic_native"} if protocol == "frozen"
                            else {"capsule_native", "capsule_raw_mix", "capsule_translated_mix"})
                self.assertEqual(checkpoints, expected)


if __name__ == "__main__":
    unittest.main()
