"""Map-style unpaired loader; torch is imported only when tensors are requested."""

import random

import numpy as np
from PIL import Image

from .preprocessing import (
    PreprocessConfig,
    load_rgb,
    normalize,
    preprocess,
    transform_mask,
)


class UnpairedDataset:
    def __init__(
        self, records, config=PreprocessConfig(), training=True, as_tensor=True
    ):
        self.a = [r for r in records if r["domain"] == "CE" and not r.get("error")]
        self.b = [r for r in records if r["domain"] == "ENDO" and not r.get("error")]
        if not self.a or not self.b:
            raise ValueError("Both domains must have decodable records")
        self.config, self.training, self.as_tensor = config, training, as_tensor

    def __len__(self):
        return max(len(self.a), len(self.b))

    def _load(self, record):
        image = load_rgb(record["path"])
        source_size = image.size
        image, geometry = preprocess(image, self.config, training=self.training)
        array = normalize(image)
        if self.as_tensor:
            import torch

            array = torch.from_numpy(array)
        sample = {
            "image": array,
            "path": record["path"],
            "domain": record["domain"],
            "patient_id": record.get("patient_id") or "",
            "video_id": record.get("video_id") or "",
            "pathology_label": record.get("label") or "",
            "mask_path": record.get("mask_path") or "",
        }
        if record.get("mask_path"):
            with Image.open(record["mask_path"]) as mask:
                if mask.size != source_size:
                    raise ValueError("Mask dimensions differ from source")
                mask = np.array(transform_mask(mask, geometry), dtype=np.int64)
            if self.as_tensor:
                mask = torch.from_numpy(mask)
            sample["mask"] = mask
        return sample

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.training:
            # Both draws independent, with replacement; DataLoader worker seeds apply.
            a, b = random.choice(self.a), random.choice(self.b)
        else:
            a, b = self.a[index % len(self.a)], self.b[index % len(self.b)]
        return {"A": self._load(a), "B": self._load(b)}


def collate_unpaired(samples):
    """Keep metadata and optional masks in per-domain lists, stack image tensors."""
    import torch

    return {
        domain: {
            "image": torch.stack([s[domain]["image"] for s in samples]),
            "metadata": [
                {k: v for k, v in s[domain].items() if k != "image"} for s in samples
            ],
        }
        for domain in ("A", "B")
    }
