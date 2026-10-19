import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from test_cyclediff import tiny_networks
from test_cyclediff_training import config_fixture
from torch import nn
from torch.nn import functional as F

from src.evaluation.cyclediff import (
    evaluate_cycle,
    infer_cycle,
    latent_validation,
    rgb_metrics,
)
from src.training.cyclediff import run_cycle
from src.utils.artifacts import create_run


class FakeCache:
    def __init__(self, root):
        self.records = {}
        for split in ("train", "validation", "test"):
            self.records[split] = []
            for i, domain in enumerate(("CE", "ENDO")):
                path = root / f"{split}_{domain}.png"
                Image.fromarray(
                    np.random.default_rng(i).integers(
                        30, 220, (256, 256, 3), dtype=np.uint8
                    )
                ).save(path)
                self.records[split].append(
                    dict(path=str(path), domain=domain, label="fixture")
                )
        self.domains = {s: {"CE": [0], "ENDO": [1]} for s in self.records}
        self.manifest = {
            "counts": {s: {"CE": 1, "ENDO": 1} for s in self.records},
            "policy": {"fixture": True},
        }
        self.provenance = {"fixture": True}
        self.data = torch.randn(2, 4, 4, 4, generator=torch.Generator().manual_seed(2))

    def tensor(self, split, indices):
        return self.data[indices].clone()

    def training_batch(self, seed, step, micro, count):
        return self.data[:1].clone(), self.data[1:].clone()

    def close(self):
        pass


class FakeFoundation(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode(self, image):
        return F.interpolate(image.mean(1, keepdim=True), size=(4, 4)).repeat(
            1, 4, 1, 1
        )

    def decode(self, latent):
        return F.interpolate(latent[:, :3], size=(256, 256))


class FakeLPIPS(nn.Module):
    def forward(self, x, y):
        return (x - y).abs().mean((1, 2, 3), keepdim=True)


class CyclePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_two_phase_runner_and_inference_evaluation(self):
        config = config_fixture()
        config.update(
            batch_size=1,
            accumulation_steps=1,
            pretrain_updates=2,
            joint_updates=2,
            validation_batch_size=1,
            validation_every=2,
            save_every=2,
            sample_every=100,
            sample_count=2,
            log_every=1,
        )
        config["sampling"] = {"steps": 2, "preview_steps": 2}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = FakeCache(root)

            def make_run(output, name, settings, provenance, resume=None):
                return create_run(root / "outputs", name, settings, provenance, resume)

            with (
                patch("src.data.cycle_latents.LatentCache", return_value=cache),
                patch(
                    "src.utils.cycle_state.cycle_provenance",
                    return_value={"fixture": True},
                ),
                patch(
                    "src.models.cyclediff.CycleNetworks",
                    side_effect=lambda *a, **k: tiny_networks(),
                ),
                patch("src.utils.artifacts.create_run", side_effect=make_run),
                patch(
                    "src.evaluation.cyclediff.freeze_foundation",
                    side_effect=lambda *a: FakeFoundation(),
                ),
            ):
                run = run_cycle(config)
            import json

            self.assertEqual(
                json.loads((run / "status.json").read_text(encoding="utf-8"))["status"],
                "completed",
            )
            state = torch.load(run / "checkpoints/pretrain.pt", weights_only=False)
            self.assertEqual(state["phase_step"], 2)
            export = run / "inference/best.pt"
            self.assertTrue(export.exists())
            before_rng = torch.get_rng_state().clone()
            networks = tiny_networks()
            networks.train()
            before_rng = torch.get_rng_state().clone()
            metrics = latent_validation(networks, cache, config, "joint")
            torch.testing.assert_close(before_rng, torch.get_rng_state())
            self.assertTrue(networks.training)
            self.assertEqual(set(metrics["mean"]), {"CE", "ENDO"})

            def checksum(path):
                return (
                    config["generator"]["weights_sha256"]
                    if str(path).endswith("dinov2.pth")
                    else config["generator"]["decoder_checkpoint_sha256"]
                )

            with (
                patch(
                    "src.models.cyclediff.CycleNetworks",
                    side_effect=lambda *a, **k: tiny_networks(),
                ),
                patch("src.utils.files.file_hash", side_effect=checksum),
                patch(
                    "src.evaluation.cyclediff.freeze_foundation",
                    side_effect=lambda *a: FakeFoundation(),
                ),
                patch("src.evaluation.cyclediff.LatentCache", return_value=cache),
                patch(
                    "src.losses.reconstruction_lpips.load_reconstruction_lpips",
                    return_value=(FakeLPIPS(), {}),
                ),
            ):
                infer_cycle(
                    export,
                    cache.records["test"][:1],
                    root / "inference",
                    device="cpu",
                    config=config,
                )
                self.assertTrue((root / "inference/mapping.json").exists())
                out = evaluate_cycle(
                    export,
                    config,
                    split="test",
                    output=root / "evaluation",
                    device="cpu",
                    per_class=0,
                )
                result = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
                self.assertFalse(result["clinical_validity_verified"])
                self.assertIn("pixel_l1_field", result["balanced_domain_mean"])

    def test_field_metrics_ignore_padding_but_full_metrics_report_it(self):
        source = torch.ones(1, 3, 32, 32) * 0.1
        source[:, :, :8] = -1
        prediction = source.clone()
        prediction[:, :, :8] = 1
        result = rgb_metrics(
            source, prediction, {"offset": [0, 8], "resized": [32, 24]}
        )
        self.assertEqual(result["pixel_l1_field"], 0)
        self.assertGreater(result["pixel_l1"], 0)


if __name__ == "__main__":
    unittest.main()
