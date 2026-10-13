import unittest

import numpy as np

from src.data.diversity import diverse_indices
from src.data.reconstruction import ReconstructionSampler


class DiversityTests(unittest.TestCase):
    def test_near_duplicate_frames_are_skipped_without_filling_cap(self):
        features = np.array(
            [[0, 0], [0.001, 0.001], [0.5, 0.5], [1, 1]], dtype=np.float32
        )
        picked = diverse_indices(features, ["video"] * 4, 4, 0.04)
        self.assertEqual(len(picked), 3)
        self.assertFalse(0 in picked and 1 in picked)
        self.assertEqual(picked, diverse_indices(features, ["video"] * 4, 4, 0.04))

    def test_video_rounds_do_not_let_large_video_dominate(self):
        features = np.array(
            [[i / 20] for i in range(20)] + [[0.2], [0.8]], dtype=np.float32
        )
        groups = ["large"] * 20 + ["small"] * 2
        picked = diverse_indices(features, groups, 4, 0.01)
        self.assertEqual([groups[i] for i in picked].count("small"), 2)

    def test_supplements_do_not_repeat_capped_classes_and_resume_is_exact(self):
        rows = [{"domain": "CE", "label": "normal"}] * 5
        rows += [
            {"domain": "CE", "label": "rare"},
            {"domain": "ENDO", "label": "normal"},
        ]
        kwargs = {"excluded_classes": [("CE", "normal")]}
        order = list(ReconstructionSampler(rows, 42, 0.5, **kwargs))
        self.assertEqual(
            sum(
                rows[i]["domain"] == "CE" and rows[i]["label"] == "normal"
                for i, _, _ in order
            ),
            5,
        )
        self.assertEqual(
            order[4:], list(ReconstructionSampler(rows, 42, 0.5, start=4, **kwargs))
        )
