import unittest

from src.data.pilot import pilot_manifest


class PilotTests(unittest.TestCase):
    def test_training_only_and_reproducible(self):
        rows = [
            {
                "path": f"{d}/{i}.jpg",
                "domain": d,
                "label": "sample",
                "patient_id": None,
                "video_id": None,
            }
            for d in ("CE", "ENDO")
            for i in range(10)
        ]
        a = pilot_manifest(rows, per_domain=5)
        self.assertEqual(a, pilot_manifest(list(reversed(rows)), per_domain=5))
        self.assertEqual(len(a["splits"]["train"]), 10)
        self.assertEqual(a["splits"]["validation"], [])
        self.assertEqual(a["splits"]["test"], [])
        self.assertTrue(
            all(
                r["patient_id"] is None and r["video_id"] is None
                for r in a["splits"]["train"]
            )
        )

    def test_empty_domain_rejected(self):
        with self.assertRaises(ValueError):
            pilot_manifest([])
