import copy
import importlib
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from test_gastronet_rae import fixture

from src.data.preprocessing import PreprocessConfig
from src.data.reconstruction import coverage, reconstruction_split
from src.data.reconstruction_training import select_data
from src.evaluation.reconstruction_streaming import assess
from src.losses.reconstruction import ReconstructionLoss
from src.models.rae_runtime import activate_rae_runtime
from src.training.rae_stage1 import run_stage1
from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.files import file_hash
from src.utils.reconstruction_checkpoints import save_state


class Stage1ReviewTests(unittest.TestCase):
    def test_whole_loop_mid_epoch_resume_matches_uninterrupted_training(self):
        # Exercise real streaming data, short final accumulation, EMA, validation,
        # exports and checkpoint restore, using a tiny decoder instead of ViTXL.
        # Optimizers lazily import Dynamo. Import it before patch.dict(sys.modules)
        # so mock cleanup cannot unload modules with registered Torch operators.
        import torch._dynamo

        optim_module = ModuleType("utils.optim_utils")

        def build_optimizer(parameters, options):
            options.setdefault("base_lr", options["optimizer"]["lr"])
            return torch.optim.AdamW(
                parameters, lr=options["base_lr"], foreach=False
            ), "fixture"

        optim_module.build_optimizer = build_optimizer
        optim_module.build_scheduler = lambda opt, updates, options: (
            torch.optim.lr_scheduler.ExponentialLR(opt, 0.9),
            "fixture",
        )
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/gastronet_reconstruction.yaml"
        )
        config.pop("train_selection", None)  # Synthetic fixture has its own split.
        config.pop("preprocessed_cache", None)
        config.update(
            name="fixture",
            device="cpu",
            epochs=2,
            steps=None,
            batch_size=2,
            accumulation_steps=2,
            workers=0,
            sample_per_class=1,
            sample_every_updates=1,
            sample_count=2,
            log_every=1,
            save_every_updates=1,
            balanced_extra_fraction=0,
            noise_tau=0.1,
            ema_decay=0.8,
            export_decoder="outputs/export.pt",
        )
        config["losses"]["lambda_lpips"] = 0
        config["generator"].update(
            encoder_size=28, weights="fixture", precision="float32"
        )
        config["preprocessing"]["size"] = 32
        original = copy.deepcopy(config)

        def reconstruction_fixture(*args):
            network = fixture()
            # Official ViTXL includes fixed positional embeddings as a Parameter.
            # They must remain outside the decoder optimizer, including on resume.
            network.decoder.register_parameter(
                "decoder_pos_embed",
                torch.nn.Parameter(torch.zeros(1, 2, 3), requires_grad=False),
            )
            return network

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            splits = {"train": [], "validation": [], "test": []}
            for split, count in (("train", 5), ("validation", 2)):
                for i in range(count):
                    image = root / f"{split}_{i}.png"
                    pixels = np.random.default_rng(
                        i + (split == "validation") * 100
                    ).integers(0, 256, (32, 40, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(image)
                    splits[split].append(
                        {
                            "path": str(image),
                            "domain": "CE" if i % 2 == 0 else "ENDO",
                            "label": "fixture",
                            "file_sha256": file_hash(image),
                        }
                    )
            from src.utils.config import write_json

            write_json(root / config["splits"], {"splits": splits})
            with (
                patch.dict(sys.modules, {"utils.optim_utils": optim_module}),
                patch("src.training.rae_stage1.PROJECT_ROOT", root),
                patch("src.data.reconstruction_training.PROJECT_ROOT", root),
                patch(
                    "src.training.rae_stage1.create_generator",
                    side_effect=reconstruction_fixture,
                ),
                patch("subprocess.check_output", return_value="fixture"),
            ):
                uninterrupted = run_stage1(copy.deepcopy(config))
                import json

                timings = [
                    json.loads(line)
                    for line in (uninterrupted / "performance.jsonl")
                    .read_text()
                    .splitlines()
                ]
                updates = [r for r in timings if r["kind"] == "update_profile"]
                self.assertEqual(updates[0]["images"], 4)
                self.assertEqual(updates[1]["images"], 1)
                self.assertIn("encoder", updates[0]["stages_seconds"])
                self.assertIn("backward", updates[0]["stages_seconds"])
                self.assertTrue(
                    (uninterrupted / "samples/initial/preview.json").is_file()
                )
                self.assertFalse((uninterrupted / "metrics/initial.json").exists())
                self.assertGreater(
                    torch.load(
                        uninterrupted / "checkpoints/best.pt", weights_only=False
                    )["step"],
                    0,
                )
                full_config = copy.deepcopy(config)
                full_config["initial_validation"] = "full"
                full_config["profiling"]["enabled"] = False
                full_run = run_stage1(full_config)
                self.assertTrue((full_run / "metrics/initial.json").is_file())
                preview_state = torch.load(
                    uninterrupted / "checkpoints/latest.pt", weights_only=False
                )
                full_state = torch.load(
                    full_run / "checkpoints/latest.pt", weights_only=False
                )
                for key, value in preview_state["modules"]["decoder"].items():
                    torch.testing.assert_close(
                        value, full_state["modules"]["decoder"][key], rtol=0, atol=0
                    )
                torch.testing.assert_close(
                    preview_state["rng"], full_state["rng"], rtol=0, atol=0
                )
                self.assertTrue(
                    (
                        uninterrupted / "samples/preview_step_0000001/preview.json"
                    ).is_file()
                )
                self.assertFalse(
                    (uninterrupted / "samples/preview_step_0000002").exists()
                )

                def interrupt_after_complete_update(path, *args, **kwargs):
                    save_state(path, *args, **kwargs)
                    if path.name == "latest.pt" and args[3] == 1:
                        raise RuntimeError("simulated interruption")

                with patch(
                    "src.training.rae_stage1.save_state",
                    side_effect=interrupt_after_complete_update,
                ):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        run_stage1(config)
                interrupted = sorted((root / "outputs/reconstruction").iterdir())[-1]
                resumed = run_stage1(config, interrupted / "checkpoints/latest.pt")
                self.assertEqual(resumed, interrupted)
                self.assertEqual(config, original)
                expected = torch.load(
                    uninterrupted / "checkpoints/latest.pt", weights_only=False
                )
                actual = torch.load(
                    resumed / "checkpoints/latest.pt", weights_only=False
                )
                self.assertEqual(expected["step"], 4)
                self.assertEqual(actual["step"], 4)
                self.assertEqual(
                    expected["best_validation_l1"], actual["best_validation_l1"]
                )
                for key, value in expected["modules"]["decoder"].items():
                    torch.testing.assert_close(
                        value, actual["modules"]["decoder"][key], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        expected["training_state"]["ema"][key],
                        actual["training_state"]["ema"][key],
                        rtol=0,
                        atol=0,
                    )
                self.assertEqual(
                    expected["training_state"]["scheduler"],
                    actual["training_state"]["scheduler"],
                )
                torch.testing.assert_close(
                    expected["rng"], actual["rng"], rtol=0, atol=0
                )

    def test_fresh_rae_activation_imports_stage1_before_checking_origin(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            runtime = repo / "runtime"
            stage1 = SimpleNamespace(__file__=str(repo / "stage1/__init__.py"))
            transformers = ModuleType("transformers")
            transformers.__file__ = str(runtime / "transformers/__init__.py")
            lock = {"runtime": {"directory": str(runtime), "packages": {}}}
            with (
                patch.dict(sys.modules, {"transformers": transformers}),
                patch("src.models.rae_runtime.verify_assets", return_value=repo),
                patch("src.models.rae_runtime.prepend_import_path"),
                patch.object(
                    importlib, "import_module", return_value=stage1
                ) as importer,
            ):
                self.assertEqual(activate_rae_runtime(lock), repo)
                importer.assert_called_once_with("stage1")

    def test_stage1_validation_rejects_numeric_bools_and_invalid_losses(self):
        original = load_settings(
            PROJECT_ROOT / "configs/experiments/gastronet_reconstruction.yaml"
        )
        for key in (
            "workers",
            "ema_decay",
            "noise_tau",
            "balanced_extra_fraction",
            "max_loss",
        ):
            config = copy.deepcopy(original)
            config[key] = True
            with self.subTest(key=key), self.assertRaises(ValueError):
                select_data(config)
        config = copy.deepcopy(original)
        config["optimizer"]["lr"] = float("nan")
        with self.assertRaises(ValueError):
            select_data(config)
        config = copy.deepcopy(original)
        config["losses"]["lambda_lpips"] = float("nan")
        with self.assertRaises(ValueError):
            select_data(config)

    def test_streaming_samples_share_directory_without_overwriting_batches(self):
        images = torch.rand(2, 3, 32, 32) * 2 - 1
        rows = [{"domain": "CE", "path": str(i), "label": None} for i in range(2)]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch(
                "src.evaluation.reconstruction_streaming.make_loader",
                return_value=[(images[i : i + 1], torch.tensor([i])) for i in range(2)],
            ),
        ):
            output = Path(temporary) / "samples"
            metrics = assess(
                fixture(),
                rows,
                PreprocessConfig(size=32),
                {"device": "cpu", "batch_size": 1},
                output=output,
            )
            self.assertEqual(len(metrics["per_image"]), 2)
            self.assertEqual(
                sorted(p.name for p in output.iterdir()),
                ["000000_CE.png", "000001_CE.png"],
            )
            for path in output.iterdir():
                with Image.open(path) as sample:
                    self.assertEqual(sample.size, (96, 56))

    def test_gallery_is_selected_during_validation_without_extra_forward_pass(self):
        model = fixture()
        images = torch.rand(2, 3, 32, 32) * 2 - 1
        rows = [{"domain": "CE", "path": str(i), "label": None} for i in range(2)]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch(
                "src.evaluation.reconstruction_streaming.make_loader",
                return_value=[(images[i : i + 1], torch.tensor([i])) for i in range(2)],
            ),
            patch.object(model, "forward", wraps=model.forward) as encoder_calls,
            patch.object(
                model, "decode_latent", wraps=model.decode_latent
            ) as decoder_calls,
        ):
            output = Path(temporary) / "samples"
            metrics = assess(
                model,
                rows,
                PreprocessConfig(size=32),
                {"device": "cpu", "batch_size": 1},
                output=output,
                sample_indices={"1": 0},
            )
            self.assertEqual(len(metrics["per_image"]), 2)
            self.assertEqual(encoder_calls.call_count, 2)
            self.assertEqual(decoder_calls.call_count, 2)
            self.assertEqual([p.name for p in output.iterdir()], ["000000_CE.png"])

    def test_streaming_assessment_restores_rng_and_frozen_modes_on_failure(self):
        model = fixture().train()
        images = torch.rand(1, 3, 32, 32) * 2 - 1
        rows = [{"domain": "CE", "path": "fixture", "label": None}]
        python_state, numpy_state, torch_state = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
        )

        def broken_evaluation(*args, **kwargs):
            random.random()
            np.random.random()
            torch.rand(1)
            raise RuntimeError("fixture failure")

        with (
            patch(
                "src.evaluation.reconstruction_streaming.make_loader",
                return_value=[(images, torch.tensor([0]))],
            ),
            patch(
                "src.evaluation.reconstruction_streaming.evaluate",
                side_effect=broken_evaluation,
            ),
            self.assertRaisesRegex(RuntimeError, "fixture failure"),
        ):
            assess(
                model,
                rows,
                PreprocessConfig(size=32),
                {"device": "cpu", "batch_size": 1},
            )
        self.assertTrue(model.training)
        self.assertTrue(model.decoder.training)
        self.assertFalse(model.encoder.training)
        self.assertEqual(random.getstate(), python_state)
        self.assertEqual(np.random.get_state()[2:], numpy_state[2:])
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)

    def test_accumulation_matches_full_batch_including_short_last_microbatch(self):
        source = torch.rand(5, 3, 32, 32) * 2 - 1
        criterion = ReconstructionLoss(
            {"lambda_l1": 1, "lambda_ssim": 0, "lambda_edge": 0}
        )
        full = fixture()
        accumulated = copy.deepcopy(full)
        criterion(source, full(source))[0].backward()
        with patch(
            "src.losses.reconstruction.box_ssim",
            side_effect=AssertionError("disabled SSIM"),
        ):
            for start in range(0, len(source), 2):
                x = source[start : start + 2]
                loss, terms = criterion(x, accumulated(x))
                self.assertEqual(set(terms), {"l1"})
                (loss * len(x) / len(source)).backward()
        for a, b in zip(full.decoder.parameters(), accumulated.decoder.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)
        self.assertTrue(all(p.grad is None for p in accumulated.encoder.parameters()))

    def test_missing_labels_and_invalid_split_search_are_explicit(self):
        result = coverage(
            {
                "train": [
                    {"domain": "CE", "label": None},
                    {"domain": "CE", "label": "rare"},
                ]
            }
        )
        self.assertEqual(len(result), 2)
        for kwargs in ({"validation_fraction": 0}, {"trials": 0}, {"seed": True}):
            with self.assertRaises(ValueError):
                reconstruction_split({}, **kwargs)
