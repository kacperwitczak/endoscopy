import random
import unittest
from collections import Counter
from types import SimpleNamespace

from src.evaluation.cyclediff import fixed_indices


class CycleSampleTests(unittest.TestCase):
    def cache(self):
        rows = []
        for domain, label, count in (
            ("CE", "Normal", 20),
            ("CE", "Ulcer", 4),
            ("ENDO", "Polyps", 6),
            ("ENDO", "Rare", 1),
        ):
            for i in range(count):
                rows.append(
                    dict(
                        path=f"{domain}/{label}/{i}",
                        domain=domain,
                        label=label,
                        video_id=f"recording-{i % 2}",
                        pixel_sha256=f"{domain}:{label}:{i}",
                    )
                )
        return SimpleNamespace(
            records={"validation": rows},
            domains={
                "validation": {
                    domain: [i for i, row in enumerate(rows) if row["domain"] == domain]
                    for domain in ("CE", "ENDO")
                }
            },
        )

    def test_two_per_class_with_no_repeated_singleton_and_different_recordings(self):
        cache = self.cache()
        before = random.getstate()
        config = {"seed": 42, "sample_per_class": 2}
        indices = fixed_indices(cache, config)
        self.assertEqual(indices, fixed_indices(cache, config))
        self.assertEqual(random.getstate(), before)
        self.assertEqual(len(indices), len(set(indices)))
        rows = [cache.records["validation"][i] for i in indices]
        self.assertEqual(
            Counter((r["domain"], r["label"]) for r in rows),
            {
                ("CE", "Normal"): 2,
                ("CE", "Ulcer"): 2,
                ("ENDO", "Polyps"): 2,
                ("ENDO", "Rare"): 1,
            },
        )
        for domain, label in (("CE", "Normal"), ("CE", "Ulcer"), ("ENDO", "Polyps")):
            self.assertEqual(
                len(
                    {
                        r["video_id"]
                        for r in rows
                        if r["domain"] == domain and r["label"] == label
                    }
                ),
                2,
            )

    def test_missing_recording_ids_and_legacy_config(self):
        cache = self.cache()
        for row in cache.records["validation"]:
            row["video_id"] = None
        self.assertEqual(
            len(fixed_indices(cache, {"seed": 42, "sample_per_class": 2})), 7
        )
        indices = fixed_indices(cache, {"seed": 42, "sample_count": 4})
        rows = [cache.records["validation"][i] for i in indices]
        self.assertEqual(len(indices), 4)
        self.assertEqual(len({(r["domain"], r["label"]) for r in rows}), 4)
