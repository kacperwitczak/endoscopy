import copy
import tempfile
import unittest
from pathlib import Path

import torch
from test_cyclediff import tiny_networks
from test_cyclediff_training import config_fixture

from src.training.cyclediff import CycleEngine, initialize_joint
from src.utils.cycle_state import save_cycle


class JointInitializationTests(unittest.TestCase):
    def test_can_disable_ema_and_change_preview_policy_without_losing_live_weights(
        self,
    ):
        old = config_fixture()
        old.pop("sample_per_class", None)
        old["sample_count"] = 16
        source = CycleEngine(tiny_networks(), old)
        source.set_phase("pretrain")
        source.step = source.phase_step = 1000
        new = {k: v for k, v in old.items() if k != "sample_count"}
        new.update(ema_decay=0, sample_per_class=2, sample_every=100)
        target = CycleEngine(tiny_networks(), new)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pretrain.pt"
            save_cycle(path, source, old, {}, {})
            metadata = initialize_joint(path, target.networks, target.ema, new, {})
        self.assertTrue(metadata["ema_disabled"])
        self.assertEqual(target.ema.modules, {})
        for key, value in source.networks.state_dict().items():
            torch.testing.assert_close(
                value, target.networks.state_dict()[key], rtol=0, atol=0
            )

    def test_early_pretrain_starts_new_joint_with_weights_and_fresh_optimizer(self):
        config = config_fixture()
        config.update(pretrain_updates=5000, joint_updates=5000, run_phase="all")
        provenance = {
            "source_digest": "old code",
            "cache": "same",
            "foundation": "same",
        }
        source = CycleEngine(tiny_networks(), config)
        source.set_phase("pretrain")
        source.step = source.phase_step = 1000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interrupted.pt"
            save_cycle(path, source, config, provenance, {})
            target = CycleEngine(tiny_networks(), config)
            current = {**config, "run_phase": "joint"}
            meta = initialize_joint(
                path,
                target.networks,
                target.ema,
                current,
                {**provenance, "source_digest": "updated trainer"},
            )
            self.assertEqual(meta["pretrain_updates_completed"], 1000)
            self.assertEqual(meta["pretrain_updates_planned"], 5000)
            for key, value in source.networks.state_dict().items():
                torch.testing.assert_close(
                    value, target.networks.state_dict()[key], rtol=0, atol=0
                )
            target.set_phase("joint")
            self.assertEqual(target.step, 0)
            self.assertEqual(target.phase_step, 0)
            self.assertTrue(all(not opt.state for opt in target.optimizers.values()))
            before = copy.deepcopy(target.networks.state_dict())
            for bad_config, bad_provenance in (
                ({**current, "batch_size": 999}, provenance),
                (current, {**provenance, "cache": "different"}),
                (current, {**provenance, "foundation": "different"}),
            ):
                with self.assertRaises(ValueError):
                    initialize_joint(
                        path, target.networks, target.ema, bad_config, bad_provenance
                    )
            for key, value in before.items():
                torch.testing.assert_close(
                    value, target.networks.state_dict()[key], rtol=0, atol=0
                )

    def test_untrained_and_joint_checkpoints_are_rejected(self):
        config = config_fixture()
        engine = CycleEngine(tiny_networks(), config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            for phase, count in (("pretrain", 0), ("joint", 1000)):
                engine.set_phase(phase)
                engine.step = engine.phase_step = count
                save_cycle(path, engine, config, {}, {})
                with self.assertRaisesRegex(ValueError, "trained pretrain"):
                    initialize_joint(path, engine.networks, engine.ema, config, {})
