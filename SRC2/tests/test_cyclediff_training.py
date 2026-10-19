import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_cyclediff import tiny_networks

from src.training.cyclediff import CycleEngine
from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.cycle_state import export_cycle, restore_cycle, save_cycle


def config_fixture():
    config = load_settings(
        PROJECT_ROOT / "configs/experiments/cyclediff_gastronet.yaml"
    )
    config.update(
        device="cpu",
        precision="float32",
        batch_size=1,
        accumulation_steps=2,
        pretrain_updates=5,
        joint_updates=5,
        warmup_updates=1,
        ema_decay=0.5,
        ema_copy_updates=1,
        gradient_clip_norm=1.0,
    )
    return config


def batch(step, micro):
    generator = torch.Generator().manual_seed(step * 13 + micro)
    return tuple(torch.randn(1, 4, 4, 4, generator=generator) for _ in range(2))


class CycleTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_resume_optimizer_rng_ema_and_phase(self):
        for phase in ("pretrain", "joint"):
            torch.manual_seed(1)
            config = config_fixture()
            engine = CycleEngine(tiny_networks(), config)
            engine.set_phase(phase)
            engine.update(batch)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.pt"
                save_cycle(path, engine, config, {"fixture": True}, {phase: 1.0})
                engine.update(batch)
                expected = copy.deepcopy(engine.networks.state_dict())
                resumed = CycleEngine(tiny_networks(), config)
                best = restore_cycle(path, resumed, config, {"fixture": True})
                self.assertEqual(best, {phase: 1.0})
                resumed.update(batch)
                self.assertEqual(resumed.step, engine.step)
                for key, value in expected.items():
                    torch.testing.assert_close(
                        value, resumed.networks.state_dict()[key], rtol=0, atol=0
                    )
                for key in engine.ema.modules:
                    for name, weight in engine.ema.modules[key].weights.items():
                        torch.testing.assert_close(
                            weight,
                            resumed.ema.modules[key].weights[name],
                            rtol=0,
                            atol=0,
                        )
                before = copy.deepcopy(resumed.networks.state_dict())
                with self.assertRaises(ValueError):
                    restore_cycle(path, resumed, config, {"fixture": False})
                for key, value in before.items():
                    torch.testing.assert_close(
                        value, resumed.networks.state_dict()[key]
                    )

    def test_accumulation_matches_full_batch_update(self):
        torch.manual_seed(3)
        config = config_fixture()
        config.update(ema_decay=0, gradient_clip_norm=1000, accumulation_steps=2)
        first = CycleEngine(tiny_networks(), config)
        second_config = {**config, "accumulation_steps": 1}
        second = CycleEngine(copy.deepcopy(first.networks), second_config)
        first.set_phase("pretrain")
        second.set_phase("pretrain")

        def fixed_time(count, **kwargs):
            return torch.full((count,), 0.3, **kwargs)

        with (
            patch("torch.rand", side_effect=fixed_time),
            patch("torch.randn_like", side_effect=torch.zeros_like),
        ):
            first.update(batch)
            second.update(
                lambda step, micro: tuple(
                    torch.cat([batch(step, 0)[i], batch(step, 1)[i]]) for i in range(2)
                )
            )
        for key, value in first.networks.state_dict().items():
            torch.testing.assert_close(
                value, second.networks.state_dict()[key], atol=2e-7, rtol=2e-6
            )

    def test_ema_warm_copy_export_restores_live_weights(self):
        config = config_fixture()
        engine = CycleEngine(tiny_networks(), config)
        engine.set_phase("joint")
        engine.update(batch)
        for name, module in engine.networks.generators().items():
            for key, value in module.state_dict().items():
                torch.testing.assert_close(value, engine.ema.modules[name].weights[key])
        engine.update(batch)
        before = copy.deepcopy(engine.networks.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inference.pt"
            export_cycle(path, engine, config, {})
            state = torch.load(path, weights_only=False)
            self.assertNotIn("optimizers", state)
            self.assertEqual(
                set(state["generators"]), set(engine.networks.generators())
            )
        for key, value in before.items():
            torch.testing.assert_close(
                value, engine.networks.state_dict()[key], rtol=0, atol=0
            )

    def test_failed_gradient_checks_do_not_partially_update(self):
        config = config_fixture()
        engine = CycleEngine(tiny_networks(), config)
        engine.set_phase("joint")
        before = copy.deepcopy(engine.networks.state_dict())
        with patch(
            "torch.nn.utils.clip_grad_norm_", side_effect=FloatingPointError("fixture")
        ):
            with self.assertRaises(FloatingPointError):
                engine.update(batch)
        self.assertEqual(engine.step, 0)
        for key, value in before.items():
            torch.testing.assert_close(
                value, engine.networks.state_dict()[key], rtol=0, atol=0
            )


if __name__ == "__main__":
    unittest.main()
