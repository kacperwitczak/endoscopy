"""Small integration checks for paired training and both benchmark directions."""

import json
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from benchamarks.shared.manifest import read_manifest, write_manifest
from benchamarks.shared.tasks import read_image

from src4.__main__ import training_config
from src4.benchmark import DEFAULT_CONFIG, run
from src4.capsule_folds import recording_folds
from src4.capsule_pilot import run as run_capsule_pilot
from src4.config import METHODS, load_config
from src4.data import PairSampler, SyntheticPairs, collect_pairs, control_degradation_options, seed_for
from src4.degradation import degrade_control_batch
from src4.fastcut_grid import VARIANTS, benchmark_grid, prepare_configs
from src4.inference import load_restorer, read_checkpoint
from src4.paths import SRC4
from src4.training import make_loader, run_training
from src4.validation_ce import CapsulePreview, save_capsule_preview, select_capsule_by_class

CLASSES = ("pyloric_region", "ileocecal_region")


class TinyCodec(nn.Module):
    """A small codec for testing the latent plumbing without external weights."""

    def encode(self, rgb):
        return F.adaptive_avg_pool2d(rgb, 16).repeat(1, 256, 1, 1)

    def decode(self, latent):
        return F.interpolate(latent[:, :3], (256, 256), mode="bilinear", align_corners=False)


def make_fixture(root):
    rng = np.random.default_rng(123)
    assigned = {
        "classic": ("translator_train", "translator_val", "expert_train", "expert_val", "test"),
        "capsule": ("expert_train", "expert_val", "test"),
    }
    rows = []
    for domain, roles in assigned.items():
        for role in roles:
            for index, label in enumerate(CLASSES):
                frame_id = f"{domain}-{role}-{index}"
                path = root / f"{frame_id}.png"
                Image.fromarray(rng.integers(0, 256, (28, 45, 3), dtype=np.uint8)).save(path)
                rows.append({
                    "sample_id": frame_id, "group_id": frame_id, "study_id": frame_id,
                    "dataset": domain, "domain": domain, "image": str(path),
                    "mask": "", "anatomy": label, "split": role,
                })
    manifest = root / "fixture.csv"
    write_manifest(manifest, rows)
    return manifest


def make_train_settings(root, manifest, method):
    config = yaml.safe_load((SRC4 / "configs/train.yaml").read_text(encoding="utf-8"))
    config.update({"device": "cpu", "output": str(root / "models")})
    config["training"].update({"epochs": 1, "workers": 0, "batch_size": 2, "sample_count": 1})
    config["training"].pop("capsule_sample_count", None)
    config["sampling"]["steps"] = 2
    config["data"].pop("telea_cache", None)
    config["data"]["image_size"] = 256 if method == "dit" else 32
    config["models"]["gan"]["options"] = {"base_channels": 8, "res_blocks": 1}
    config["models"]["fastcut"]["options"] = {"base_channels": 8, "res_blocks": 1, "num_patches": 8}
    config["models"]["unet"]["options"] = {
        "base_channels": 8, "res_blocks": 1, "time_channels": 16, "timesteps": 8,
    }
    config["models"]["dit"]["options"] = {"hidden_size": 16, "depth": 1, "heads": 2}
    filename = root / "train.yaml"
    filename.write_text(yaml.safe_dump(config), encoding="utf-8")
    return load_config(filename, method, manifest=manifest)


def tiny_expert(task, *, initialize=True):
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, len(task.classes)))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.outputs = SRC4 / "outputs"
        cls.outputs.mkdir(exist_ok=True)

    def test_synthetic_pairs_flip_both_axes_only_in_training(self):
        config = load_config(SRC4 / "configs/train_hyperkvasir_90_10.yaml", "fastcut", device="cpu")["data"]
        rows = [{"sample_id": "frame"}]
        pairs = SyntheticPairs(rows, config, seed=42)
        frame = torch.arange(128 * 128).reshape(1, 1, 128, 128)
        field = (1, 2, 123, 123)
        orientations = set()
        with patch("src4.data.read_image"), patch("src4.data.normalize_image", return_value=(frame, field)):
            for epoch in range(1, 33):
                source, target, bounds = pairs[epoch, 0]
                torch.testing.assert_close(source, target)
                orientations.add((target[0, 0, 0].item(), tuple(bounds.tolist())))
            source, target, bounds = pairs[0]
            torch.testing.assert_close(source, frame[0])
            torch.testing.assert_close(target, frame[0])
            self.assertEqual(tuple(bounds.tolist()), field)
        self.assertEqual(orientations, {
            (0, (1, 2, 123, 123)),
            (127, (1, 3, 123, 123)),
            (16256, (4, 2, 123, 123)),
            (16383, (4, 3, 123, 123)),
        })

    def test_june_recipe_uses_bicubic_frames_and_legacy_batch_degradation(self):
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            config = load_config(SRC4 / "configs/train_june_control.yaml", "unet", manifest=manifest,
                                 device="cpu", epochs=1)
            config["training"].update(batch_size=2, workers=0, sample_count=1, capsule_sample_count=0)
            config["model"].update(base_channels=8, res_blocks=1, timesteps=8, time_channels=16)
            config["data"].pop("telea_cache")
            config["output"] = str(root / "models")
            config["sampling"]["steps"] = 2
            recipe = control_degradation_options(config["data"])
            self.assertEqual((recipe.min_strength, recipe.max_strength), (0.5, 1.0))
            self.assertTrue(all(getattr(recipe, key) for key in config["data"]["degradation"]["probabilities"]))
            output = run_training(config)
            restorer = load_restorer(output / "best.pt", "cpu")
            row = read_manifest(manifest)[0]
            model_input, field = restorer.prepare_image(read_image(row))
            with Image.open(row["image"]) as image:
                pixels = np.array(image.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC))
            expected = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float().div(255).mul(2).sub(1)
            torch.testing.assert_close(model_input, expected, rtol=0, atol=0)
            self.assertEqual(field, (0, 0, 128, 128))
            self.assertEqual(restorer.restore(read_image(row)).shape, read_image(row).shape)
            config["training"].update(epochs=2, degradation_probability=0.75)
            with patch("src4.training.degrade_control_batch", wraps=degrade_control_batch) as degrade:
                continuation = run_training(config, resume=output / "latest.pt", resume_output=root / "continuation")
            training_recipe, validation_recipe = [call.args[1] for call in degrade.call_args_list]
            self.assertEqual(set(training_recipe.probabilities.values()), {0.75})
            self.assertEqual(validation_recipe.probabilities, recipe.probabilities)
            self.assertEqual(read_checkpoint(output / "latest.pt")["epoch"], 1)
            self.assertEqual(read_checkpoint(continuation / "best.pt")["epoch"], 2)

    def test_default_pixel_models_share_recipe_and_replace_no_op_downsampling(self):
        methods = ("gan", "fastcut", "unet")
        configs = [load_config(training_config(method, None), method, device="cpu") for method in methods]
        data = configs[0]["data"]
        self.assertTrue(all(config["data"] == data for config in configs))
        recipe = control_degradation_options(data)
        self.assertEqual(set(recipe.probabilities.values()), {0.9})
        images = torch.rand(8, 3, 128, 128).mul_(2).sub_(1)
        with (
            patch("src4.degradation._downsample_quality", side_effect=lambda image, strength: image),
            patch("src4.degradation.F.interpolate", wraps=F.interpolate) as interpolate,
        ):
            degraded = degrade_control_batch(images, recipe)
        self.assertEqual([call.kwargs["size"] for call in interpolate.call_args_list], [(64, 64), (128, 128)])
        self.assertEqual(degraded.shape, images.shape)

    def test_degradation_probabilities_apply_to_each_frame(self):
        config = load_config(training_config("unet", None), "unet", device="cpu")
        recipe = control_degradation_options(config["data"])
        always = replace(recipe, probabilities=dict.fromkeys(recipe.probabilities, 1.0))
        images = torch.rand(2, 3, 32, 32).mul_(2).sub_(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            reference = degrade_control_batch(images, always)
            torch.manual_seed(42)
            draws = torch.tensor([0.89, 0.91]).view(2, 1, 1, 1)
            with patch("src4.degradation.torch.rand", return_value=draws) as draw:
                output = degrade_control_batch(images, recipe)
        self.assertEqual(draw.call_count, 6)
        torch.testing.assert_close(output[0], reference[0])
        torch.testing.assert_close(output[1], images[1])

    def test_dual_capsule_preview_reuses_frames_and_noise(self):
        class PreviewModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def restore(self, source, *, steps, generator, img2img_strength):
                noise = torch.randn(source.shape, generator=generator)
                self.calls.append((steps, img2img_strength, source.clone(), noise))
                return source

        config = load_config(SRC4 / "configs/train_unet_june_30.yaml", "unet", device="cpu")
        self.assertEqual(config["training"]["epochs"], 30)
        self.assertEqual(config["model"]["img2img_strength"], 0.45)
        inputs = torch.stack((torch.zeros(3, 128, 128), torch.ones(3, 128, 128)))
        model = PreviewModel()
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            output = Path(directory)
            for epoch in (1, 2):
                save_capsule_preview(model, CapsulePreview(inputs), config, torch.device("cpu"), output, epoch)
                with Image.open(output / f"validation_ce_{epoch:04d}.png") as panel:
                    self.assertEqual(panel.size, (400, 290))
        self.assertEqual([(steps, strength) for steps, strength, _, _ in model.calls],
                         [(40, 0.45)] * 2 + [(40, 0.65)] * 2 + [(40, 0.45)] * 2 + [(40, 0.65)] * 2)
        for index in (0, 1):
            reference = model.calls[index]
            for other in model.calls[index + 2::2]:
                torch.testing.assert_close(reference[2], other[2], rtol=0, atol=0)
                torch.testing.assert_close(reference[3], other[3], rtol=0, atol=0)

    def test_capsule_preview_uses_two_frames_per_class_and_prefers_distinct_recordings(self):
        rows = [
            {"sample_id": f"{label}-{video}-{index}", "group_id": video,
             "image": str(Path(label) / f"{video}-{index}.png"), "domain": "capsule", "split": split}
            for label, videos in (("Normal clean mucosa", ("a", "b")), ("Polyp", ("c",)))
            for video, split in [(video, "expert_train") for video in videos] + [("held-out", "test")]
            for index in range(3)
        ]
        selection = select_capsule_by_class(rows, 2, seed=42)
        self.assertEqual(selection, select_capsule_by_class(list(reversed(rows)), 2, seed=42))
        self.assertEqual(len({row["sample_id"] for row in selection}), 4)
        self.assertEqual({row["group_id"] for row in selection}, {"a", "b", "c"})

    def test_capsule_folds_keep_recordings_together(self):
        rows = [
            {"sample_id": f"frame-{video}-{label}", "group_id": f"recording-{video}", "anatomy": label}
            for video in range(10) for label in CLASSES
        ]
        holdout = [{"sample_id": "holdout-frame", "group_id": "holdout-recording"}]
        folds = recording_folds(rows, holdout, CLASSES, seed=42)
        self.assertEqual(folds, recording_folds(rows[::-1], holdout, CLASSES, seed=42))
        self.assertEqual(len(folds), 5)
        self.assertCountEqual([row["sample_id"] for fold in folds for row in fold.test],
                              [row["sample_id"] for row in rows])
        for fold in folds:
            train, val, test = ({row["group_id"] for row in split}
                                for split in (fold.train, fold.validation, fold.test))
            self.assertFalse(train & val or train & test or val & test)
            self.assertNotIn(holdout[0]["group_id"], train | val | test)
            for split in (fold.train, fold.validation, fold.test):
                self.assertEqual({row["anatomy"] for row in split}, set(CLASSES))
        with self.assertRaisesRegex(ValueError, "both development and the original CE test"):
            recording_folds(rows, [rows[0]], CLASSES, seed=42)

    def test_paired_training_checkpoint_and_benchmark(self):
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            rows = read_manifest(manifest)
            capsule = next(row for row in rows if row["domain"] == "capsule")
            image = read_image(capsule)
            benchmark_settings = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            benchmark_settings.update({
                "image_size": 32, "device": "cpu", "seeds": [42], "bootstrap_repeats": 4,
                "training": {"epochs": 1, "steps_per_epoch": 1, "batch_size": 2, "lr": 0.0003},
                "model": {"architecture": "resnet50", "weights": None},
            })
            benchmark_config = root / "benchmark.yaml"
            benchmark_config.write_text(yaml.safe_dump(benchmark_settings), encoding="utf-8")
            pilot_checkpoints = {}
            for method in METHODS:
                with self.subTest(method=method), patch(
                    "src4.models.dit.load_foundation", side_effect=lambda *_: TinyCodec()
                ):
                    config = make_train_settings(root, manifest, method)
                    if method == "fastcut":
                        config["data"].pop("vertical_flip")
                    output = run_training(config)
                    if method != "dit":
                        pilot_checkpoints[method] = output / "best.pt"
                    state = read_checkpoint(output / "best.pt")
                    self.assertEqual(set(state["fit_groups"]), {"translator_train", "translator_val"})
                    self.assertEqual(state["epoch"], 1)
                    self.assertTrue((output / "validation_0001.png").is_file())
                    with Image.open(output / "validation_ce_0001.png") as panel:
                        size = config["data"]["image_size"]
                        self.assertEqual(panel.size, (2 * size + 12, size + 30))
                    frames = json.loads((output / "validation_ce_frames.json").read_text(encoding="utf-8"))
                    self.assertEqual([frame["split"] for frame in frames], ["expert_val"])
                    restorer = load_restorer(output / "best.pt", torch.device("cpu"))
                    restored = restorer.restore(image, seed=13)
                    self.assertEqual(restored.shape, image.shape)
                    torch.testing.assert_close(restored, restorer.restore(image, seed=13), rtol=0, atol=0)
                    with patch("benchamarks.shared.tasks.Task.model", new=tiny_expert):
                        reports = run(
                            manifest, output / "best.pt", benchmark_config,
                            output=root / "benchmarks",
                        )
                    frozen, training = [
                        json.loads(reports[name].read_text(encoding="utf-8"))["results"][0]
                        for name in ("frozen", "training")
                    ]
                    self.assertEqual((frozen["target"], frozen["expert_domain"]), ("capsule", "classic"))
                    self.assertEqual(training["target"], "capsule")
                    self.assertEqual(set(training["scores"]), {"native", "raw_mix"})
                    if method == "gan":
                        config["training"]["epochs"] = 2
                        config["training"]["capsule_sample_count"] = 2
                        run_training(config, resume=output / "latest.pt")
                        resumed = read_checkpoint(output / "latest.pt")
                        self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2])
                        with Image.open(output / "validation_ce_0002.png") as panel:
                            self.assertEqual(panel.size, (2 * size + 12, 2 * size + 34))
                    if method == "fastcut":
                        config["training"]["epochs"] = 2
                        config["data"]["vertical_flip"] = True
                        with self.assertRaisesRegex(ValueError, "Resume requires"):
                            run_training(config, resume=output / "latest.pt")
                        run_training(config, resume=output / "latest.pt", enable_vertical_flip_on_resume=True)
                        resumed = read_checkpoint(output / "latest.pt")
                        self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2])
                        self.assertTrue(resumed["config"]["data"]["vertical_flip"])

            with patch("benchamarks.shared.tasks.Task.model", new=tiny_expert):
                pilot = run_capsule_pilot(manifest, pilot_checkpoints, root / "pilot",
                                          config_path=benchmark_config, batch_size=2)
            report = json.loads(pilot.read_text(encoding="utf-8"))
            self.assertEqual(report["seed"], 42)
            self.assertEqual(report["validation_format"], "original_ce")
            self.assertEqual(report["test_format"], "original_ce")
            self.assertEqual(set(report["results"]), {"native", "gan", "fastcut", "unet"})
            for variant in report["results"]:
                predictions = json.loads((pilot.parent / variant / "test.json").read_text(encoding="utf-8"))
                self.assertEqual({row["sample_id"] for row in predictions}, {"capsule-test-0", "capsule-test-1"})
            with patch("benchamarks.shared.tasks.Task.model", new=tiny_expert):
                matched = run_capsule_pilot(manifest, pilot_checkpoints, root / "matched",
                                            config_path=benchmark_config, batch_size=2, matched_from=pilot.parent)
            matched_report = json.loads(matched.read_text(encoding="utf-8"))
            self.assertEqual(matched_report["test_format"], "matched_ce")
            self.assertEqual(matched_report["results"]["native"], report["results"]["native"])
            for variant in pilot_checkpoints:
                self.assertEqual(len(list((matched.parent / variant / "validation_frames").glob("*.png"))), 2)
                self.assertEqual(len(list((matched.parent / variant / "test_frames").glob("*.png"))), 2)
                self.assertIn("original_ce_test", matched_report["results"][variant])
            with patch("benchamarks.shared.tasks.Task.model", new=tiny_expert):
                direct = run_capsule_pilot(manifest, pilot_checkpoints, root / "direct",
                                           config_path=benchmark_config, batch_size=2, matched=True)
            direct_report = json.loads(direct.read_text(encoding="utf-8"))
            self.assertEqual(direct_report["results"], matched_report["results"])
            self.assertTrue((direct.parent / "native" / "best.pt").is_file())
            with patch("benchamarks.shared.tasks.Task.model", new=tiny_expert):
                grid = benchmark_grid(manifest, dict.fromkeys(VARIANTS, pilot_checkpoints["fastcut"]),
                                      root / "grid_benchmark", benchmark_config)
            grid_report = json.loads(grid.read_text(encoding="utf-8"))
            self.assertEqual(set(grid_report["results"]), {"native", *VARIANTS})
            self.assertTrue(all(item["method"] == "fastcut" for item in grid_report["restorers"].values()))
            self.assertEqual(set(grid_report["test_macro_f1_differences"].values()), {0.0})

    def test_fastcut_grid_changes_only_resolution_and_strength(self):
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            _, paths = prepare_configs(Path(directory).resolve())
            common = None
            for name, path in paths.items():
                config = load_config(path, "fastcut", device="cpu")
                size, low, high = VARIANTS[name]
                self.assertEqual(config["training"]["batch_size"], 8)
                self.assertEqual(config["training"]["epochs"], 15)
                self.assertEqual(config["data"].pop("image_size"), size)
                self.assertEqual(config["data"]["degradation"].pop("min_strength"), low)
                self.assertEqual(config["data"]["degradation"].pop("max_strength"), high)
                config.pop("output")
                if common is None:
                    common = config
                self.assertEqual(config, common)

    def test_transfer_uses_reverse_donors_and_original_capsule_test(self):
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            rows = read_manifest(manifest)
            cache = root / "mapping.json"
            records = []
            for row in rows:
                if (row["domain"], row["split"]) != ("classic", "expert_train"):
                    continue
                with Image.open(row["image"]) as image:
                    rgb = image.convert("RGB")
                    width, height = rgb.size
                    filename = Path(row["image"]).stem + "-translated.png"
                    Image.fromarray(255 - np.asarray(rgb)).save(root / filename)
                    records.append({
                        "rgb_sha256": sha256(rgb.tobytes()).hexdigest(), "file": filename,
                        "geometry": {"offset": [0, 0], "resized": [width, height],
                                     "field_bbox": [0, 0, width, height]},
                    })
            mapping = {"direction": "ENDO_TO_CE", "complete": True, "checkpoint_sha256": "0" * 64, "records": records}
            settings = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            settings.update({
                "device": "cpu", "image_size": 32, "seeds": [42], "bootstrap_repeats": 4,
                "training": {"epochs": 1, "steps_per_epoch": 1, "batch_size": 2, "lr": 0.0003},
                "model": {"architecture": "resnet50", "weights": None},
            })
            config = root / "benchmark.yaml"
            config.write_text(yaml.safe_dump(settings), encoding="utf-8")
            cache.write_text(json.dumps({**mapping, "direction": "CE_TO_ENDO"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "complete ENDO_TO_CE cache"):
                run(manifest, config_path=config, protocol="training", output=root, reverse_cache=cache)
            cache.write_text(json.dumps(mapping), encoding="utf-8")
            with patch("benchamarks.shared.tasks.Task.model", new=tiny_expert):
                report = run(manifest, config_path=config, protocol="training", output=root, reverse_cache=cache)["training"]
            result = json.loads(report.read_text(encoding="utf-8"))["results"][0]
            self.assertEqual(result["target"], "capsule")
            self.assertEqual(set(result["scores"]), {"native", "raw_mix", "translated_mix"})
            self.assertIn("translated_mix_minus_raw_mix", result["effects"])
            predictions = json.loads((report.parent / "seed_42/capsule_translated_mix.json").read_text(encoding="utf-8"))
            self.assertEqual({item["sample_id"] for item in predictions}, {"capsule-test-0", "capsule-test-1"})

    def test_pairs_keep_rng_and_validation_fixed(self):
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            config = make_train_settings(root, manifest, "gan")["data"]
            rows = collect_pairs(read_manifest(manifest), config, config["seed"])
            data = SyntheticPairs(rows["translator_val"], config, config["seed"])
            rng_before = torch.random.get_rng_state()
            first = data[0]
            second = data[0]
            self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
            for original, repeated in zip(first, second):
                torch.testing.assert_close(original, repeated, rtol=0, atol=0)

    def test_worker_pool_reuses_workers_and_keeps_epoch_pairs(self):
        with tempfile.TemporaryDirectory(dir=self.outputs) as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            config = make_train_settings(root, manifest, "gan")["data"]
            config["degradation"]["probabilities"]["noise"] = 1.0
            seed = config["seed"]
            rows = collect_pairs(read_manifest(manifest), config, seed)
            train_rows = rows["translator_train"]
            val_rows = rows["translator_val"][:1]
            sampler = PairSampler(len(train_rows), len(val_rows), seed)
            dataset = SyntheticPairs(train_rows + val_rows, config, seed)
            loader = make_loader(
                dataset, {"batch_size": 1, "workers": 1}, torch.device("cpu"),
                seed, sampler=sampler,
            )
            worker_iterator = None
            train_batches = []
            validation_batches = []
            for epoch in (1, 2):
                sampler.epoch = epoch
                iterator = iter(loader)
                if worker_iterator is None:
                    worker_iterator = iterator
                self.assertIs(iterator, worker_iterator)
                batches = list(iterator)
                legacy = DataLoader(
                    SyntheticPairs(train_rows, config, seed, epoch=epoch),
                    batch_size=1, shuffle=True,
                    generator=torch.Generator().manual_seed(seed_for(seed, epoch)),
                )
                self.assertEqual(len(batches), len(train_rows))
                for actual, expected in zip(batches, legacy):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                train_batches.append(batches[0][0])

                sampler.epoch = None
                iterator = iter(loader)
                self.assertIs(iterator, worker_iterator)
                batches = list(iterator)
                self.assertEqual(len(batches), len(val_rows))
                expected = SyntheticPairs(val_rows, config, seed)[0]
                torch.testing.assert_close(
                    tuple(t[0] for t in batches[0]), expected, rtol=0, atol=0,
                )
                validation_batches.append(batches[0][0])

            self.assertFalse(torch.equal(*train_batches))
            self.assertTrue(torch.equal(*validation_batches))


if __name__ == "__main__":
    unittest.main()
