import unittest

import torch

from src.data.splits import grouped_split, split_policy, validate_splits


class CompletionTests(unittest.TestCase):
    def test_fallback_preserves_known_groups_and_duplicates(self):
        rows = [
            {
                "path": f"{d}/{i}",
                "domain": d,
                "patient_id": None,
                "video_id": f"ce{i // 2}" if d == "CE" else None,
                "pixel_sha256": f"{d}{i}",
            }
            for d in ("CE", "ENDO")
            for i in range(24)
        ]
        rows[-1]["pixel_sha256"] = rows[0]["pixel_sha256"]
        result = grouped_split(rows, allow_missing_groups=True)
        self.assertEqual(result, grouped_split(rows[::-1], allow_missing_groups=True))
        self.assertTrue(validate_splits(result))
        policy = split_policy(rows, True)
        self.assertFalse(policy["patient_video_leakage_verified"])
        self.assertEqual(policy["missing_group_counts"], {"ENDO": 24})
        self.assertTrue(
            all(r["patient_id"] is None for records in result.values() for r in records)
        )

    def test_export_wrapper_embedding_and_generator_gradient(self):
        from torchvision.models import resnet18

        from src.models.feature_encoder import ResNetFeatures

        torch.set_num_threads(2)
        encoder = ResNetFeatures(
            resnet18(weights=None), (1, 2), embedding=True, size=32
        ).eval()
        for p in encoder.parameters():
            p.requires_grad_(False)
        image = torch.rand(1, 3, 32, 32, requires_grad=True)
        vector = encoder(image)
        self.assertEqual(tuple(vector.shape), (1, 192))
        vector.sum().backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertGreater(float(image.grad.abs().sum()), 0)
        traced = torch.jit.trace(encoder, image.detach())
        torch.testing.assert_close(traced(image.detach()), vector.detach())


if __name__ == "__main__":
    unittest.main()
