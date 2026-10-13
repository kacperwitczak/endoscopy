import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_gastronet_rae import fixture

from src.data.preprocessing import PreprocessConfig
from src.models.rae_runtime import activate_rae_runtime
from src.training.decoder_profile import measure_decoder
from src.utils.config import PROJECT_ROOT, load_settings


class DecoderProfileTests(unittest.TestCase):
    def test_short_epoch_cycles_sampler_and_weights_partial_update(self):
        activate_rae_runtime(load_settings(PROJECT_ROOT / "rae_models.lock.yaml"))
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/gastronet_reconstruction.yaml"
        )
        config.update(device="cpu", batch_size=2, accumulation_steps=2, ema_decay=0)
        config["losses"]["lambda_lpips"] = 0
        config["balanced_extra_fraction"] = 0
        records = [{"domain": "CE", "label": "rare"} for _ in range(5)]
        model = fixture()
        model.decoder.register_parameter(
            "decoder_pos_embed", torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        )
        epochs, loss_weights = [], []

        def loader(rows, prep, settings, training, sampler):
            class Dataset(torch.utils.data.Dataset):
                def __getitem__(self, key):
                    index, epoch, _ = key
                    epochs.append(epoch)
                    return torch.zeros(3, 32, 32), index

                def __len__(self):
                    return len(rows)

            return torch.utils.data.DataLoader(Dataset(), batch_size=2, sampler=sampler)

        def criterion(x, y):
            # A single scalar makes every microbatch's accumulation weight visible.
            scalar = torch.ones((), requires_grad=True)
            scalar.register_hook(lambda gradient: loss_weights.append(float(gradient)))
            return y.square().mean() + scalar, {}

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch(
                "src.training.decoder_profile.select_data",
                return_value=(
                    PreprocessConfig(size=32),
                    {},
                    {"train": records},
                    {"updates_per_epoch": 2},
                ),
            ),
            patch("src.training.decoder_profile.create_generator", return_value=model),
            patch("src.training.decoder_profile.make_loader", side_effect=loader),
            patch(
                "src.training.decoder_profile.ReconstructionLoss",
                return_value=criterion,
            ),
            patch(
                "src.training.decoder_profile.create_run",
                return_value=Path(temporary),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            measure_decoder(config, steps=2)
            result = json.loads(
                (Path(temporary) / "metrics.json").read_text(encoding="utf-8")
            )
        self.assertEqual([row["images"] for row in result["updates"]], [4, 1, 4, 1])
        self.assertEqual(
            [row["microbatches"] for row in result["updates"]], [2, 1, 2, 1]
        )
        self.assertEqual(epochs, [0] * 5 + [1] * 5)
        self.assertEqual(loss_weights, [0.5, 0.5, 1, 0.5, 0.5, 1])
        self.assertGreater(result["updates"][1]["lr"], result["updates"][0]["lr"])
        self.assertIsNone(model.decoder.decoder_pos_embed.grad)
