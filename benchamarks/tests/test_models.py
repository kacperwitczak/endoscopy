import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.models import ResNet50_Weights, resnet50

from ..shared.models import model_spec
from ..shared.tasks import Task
from ..shared.training import load_expert, set_seed


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = dict(task="anatomy", classes=["pyloric_region", "ileocecal_region"],
                           image_size=32, model=dict(architecture="resnet50", weights="IMAGENET1K_V2"))

    def test_defaults_and_invalid_weights(self):
        self.assertEqual(model_spec(dict(task="anatomy")),
                         dict(architecture="resnet50", weights=None))
        self.assertEqual(model_spec(dict(task="segmentation")),
                         dict(architecture="fcn_resnet50", weights=None))
        for spec in (dict(architecture="typo"), dict(weights="DEFAULT"), dict(pretrained=True)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                model_spec(dict(self.config, model=spec))

    def test_pretrained_backbone_new_head_and_seed(self):
        # Exercise torchvision's actual pretrained loading path without a network download.
        reference = resnet50(weights=None)
        with torch.no_grad():
            reference.conv1.weight.fill_(0.25)
        state = reference.state_dict()
        del reference
        task = Task(self.config)
        with patch.object(ResNet50_Weights, "get_state_dict", return_value=state) as download:
            set_seed(42)
            first = task.model()
            head = first.fc.weight.detach().clone()
            self.assertTrue(torch.all(first.conv1.weight == 0.25))
            self.assertEqual(first.fc.out_features, 2)
            self.assertTrue(all(p.requires_grad for p in first.parameters()))
            first.eval()
            with torch.no_grad():
                self.assertEqual(first(torch.rand(2, 3, 32, 32)).shape, (2, 2))
            del first
            set_seed(42)
            second = task.model()
            self.assertTrue(torch.equal(head, second.fc.weight))
            self.assertEqual(download.call_count, 2)

    def test_checkpoint_reload_skips_pretraining_and_checks_initialization(self):
        task = Task(self.config)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = task.model(initialize=False)
            state = dict(model=model.state_dict(), model_spec=task.model_spec, task=task.name,
                         classes=task.classes, image_size=task.size, domain="capsule", variant="native",
                         manifest_sha256="test-digest")
            torch.save(state, base / "expert.pt")
            del model, state
            spec = dict(checkpoint="expert.pt")
            with patch.object(ResNet50_Weights, "get_state_dict", side_effect=AssertionError("download")):
                predict = load_expert(spec, task, "capsule", torch.device("cpu"), base, "test-digest", True)
                self.assertEqual(predict(torch.rand(1, 3, 32, 32)).shape, (1, 2))
                del predict
            scratch = Task(dict(self.config, model=dict(architecture="resnet50", weights=None)))
            with self.assertRaisesRegex(ValueError, "model_spec"):
                load_expert(spec, scratch, "capsule", torch.device("cpu"), base, "test-digest", True)

    def test_legacy_checkpoint_is_randomly_initialized_resnet(self):
        task = Task(dict(self.config, model=dict(weights=None)))
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = task.model()
            state = dict(model=model.state_dict(), task=task.name, classes=task.classes,
                         image_size=task.size, domain="capsule", variant="native", manifest_sha256="old")
            torch.save(state, base / "legacy.pt")
            del model, state
            predict = load_expert(dict(checkpoint="legacy.pt"), task, "capsule", torch.device("cpu"),
                                  base, "old", True)
            self.assertEqual(predict(torch.rand(1, 3, 32, 32)).shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
