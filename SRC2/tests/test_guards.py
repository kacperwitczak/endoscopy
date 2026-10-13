import unittest
from types import SimpleNamespace

import torch

from src.models.upstream import build_model
from src.training.guards import current_losses, install_guards


class GuardTests(unittest.TestCase):
    def test_invalid_values_block_update_in_all_checks(self):
        for kind, bad in (
            ("parameter", float("nan")),
            ("parameter", float("inf")),
            ("gradient", float("nan")),
            ("gradient", float("inf")),
            ("loss", float("nan")),
            ("loss", float("inf")),
            ("loss", 101.0),
        ):
            parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(3)]
            optimizer = torch.optim.Adam(parameters)
            for p in parameters:
                p.grad = torch.ones_like(p)
            model = SimpleNamespace(
                optimizers=[optimizer], loss_names=["G"], loss_G=torch.tensor(1.0)
            )
            if kind == "parameter":
                with torch.no_grad():
                    parameters[-1][0] = bad
            elif kind == "gradient":
                parameters[-1].grad[0] = bad
            else:
                model.loss_G = torch.tensor(bad)
            hooks = install_guards(model, 100)
            with self.assertRaises(FloatingPointError):
                optimizer.step()
            self.assertEqual(optimizer.state, {})
            for hook in hooks:
                hook.remove()

    def test_loss_collection_preserves_values_and_valid_step(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        optimizer = torch.optim.Adam([p])
        model = SimpleNamespace(
            device=torch.device("cpu"),
            optimizers=[optimizer],
            loss_names=["G", "edge", "feature"],
            loss_G=torch.tensor(1.25, requires_grad=True),
            loss_edge=torch.tensor(0.01),
            loss_feature=0.0,
        )
        expected = {
            n: float(getattr(model, "loss_" + n).detach())
            if isinstance(getattr(model, "loss_" + n), torch.Tensor)
            else getattr(model, "loss_" + n)
            for n in model.loss_names
        }
        self.assertEqual(current_losses(model), expected)
        hooks = install_guards(model, 100)
        optimizer.step()
        self.assertFalse(torch.equal(p.detach(), torch.ones(2)))
        reference = torch.nn.Parameter(torch.ones(2))
        reference.grad = torch.ones_like(reference)
        reference_optimizer = torch.optim.Adam([reference])
        reference_optimizer.step()
        torch.testing.assert_close(p, reference, rtol=0, atol=0)
        for key in optimizer.state[p]:
            torch.testing.assert_close(
                optimizer.state[p][key],
                reference_optimizer.state[reference][key],
                rtol=0,
                atol=0,
            )
        for hook in hooks:
            hook.remove()

    def test_batch_mismatch_rejected_before_loading_model(self):
        with self.assertRaisesRegex(ValueError, "must match"):
            build_model({"batch_size": 5, "upstream": {"batch_size": 8}}, "cpu")
