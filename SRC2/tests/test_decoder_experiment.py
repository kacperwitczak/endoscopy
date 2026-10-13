import unittest

from src.utils.config import PROJECT_ROOT, load_settings


class DecoderExperimentTests(unittest.TestCase):
    def test_reconstruction_experiment_trains_decoder_without_gan(self):
        config = load_settings(
            PROJECT_ROOT / "configs/experiments/gastronet_reconstruction.yaml"
        )
        self.assertNotIn("adversarial", config)
        self.assertNotIn("decoder_checkpoint", config["generator"])
        self.assertEqual(config["generator"]["type"], "gastronet_rae")
        self.assertEqual(config["generator"]["encoder_size"], 224)
        self.assertEqual(config["generator"]["input_resize"], "bicubic")
        self.assertEqual(config["preprocessing"]["geometry"], "pad")
        self.assertEqual(config["preprocessing"]["size"], 256)
        self.assertFalse(config["preprocessing"]["crop_black_border"])
        self.assertTrue(config["preprocessing"]["horizontal_flip"])
        self.assertTrue(config["augmentation"]["vertical_flip"])
        self.assertEqual(config["preprocessing"]["max_crop_fraction"], 0)
