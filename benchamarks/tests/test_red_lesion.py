import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from benchamarks.training_transfer.red_lesion.data import read_capsule, mask_pixels
from benchamarks.training_transfer.red_lesion.review import geometry_check


class RedLesionDataTests(unittest.TestCase):
    def test_reads_positive_and_negative_masks_from_different_metadata_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("A", "B", "masks"):
                (root / name).mkdir()
            rows, groups = [], []
            for idx, positive in enumerate((True, False)):
                filename = f"Set1_{idx}.png"
                Image.new("RGB", (4, 4), (idx, 0, 0)).save(root / "A" / filename)
                Image.new("L", (4, 4), 255 if positive else 0).save(root / "B" / filename)
                digest = hashlib.md5((root / "A" / filename).read_bytes()).hexdigest()
                rows.append(dict(
                    sample_id=f"image:red-lesion-endoscopy:Set1_{idx}",
                    source_type="image", dataset="red-lesion-endoscopy", file_path=f"A/{filename}",
                    annotation_path="" if positive else f"B/{filename}",
                    mask_path=f"B/{filename}" if positive else "", image_md5=digest,
                    is_negative=str(not positive), finding_raw="red-lesion" if positive else "empty-mask",
                    procedure="capsule-small-bowel", extra_json='{"source_block":"png320"}',
                ))
                groups.append(dict(sample_id=rows[-1]["sample_id"], dataset="red-lesion-endoscopy",
                                   study_id="block", group_id="block", group_quality="proxy"))
            for name, entries in (("merged-labels", rows), ("split-manifest", groups)):
                with (root / f"{name}.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(entries[0]))
                    writer.writeheader()
                    writer.writerows(entries)
            excluded = []
            frames = read_capsule(root, root, root, excluded)
            self.assertEqual(excluded, [])
            self.assertEqual([r["positive"] for r in frames], ["1", "0"])
            self.assertFalse(mask_pixels(Path(frames[1]["mask"]), "gray").any())

    def test_registered_field_does_not_hide_cut_foreground(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[3:5, 3:5] = True
        geometry = dict(field_bbox=[2, 1, 9, 8], crop=[0, 0, 6, 7],
                        resized=[6, 7], flip=False)
        self.assertEqual(geometry_check(mask, geometry), (0, ""))
        mask[0, 3] = True
        self.assertEqual(geometry_check(mask, geometry), (1, "foreground_clipped_by_translator"))
