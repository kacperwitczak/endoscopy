from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from .manifest import decode_mask
from .models import build_model, model_spec


def read_image(row):
    with Image.open(row["image"]) as im:
        return TF.to_tensor(im.convert("RGB")).unsqueeze(0)


def resize(image, size):
    return F.interpolate(image, size=size, mode="bilinear", align_corners=False, antialias=True)


class Task:
    def __init__(self, config):
        self.name = config["task"]
        if self.name not in ("anatomy", "polyp", "segmentation"):
            raise ValueError("task must be anatomy, polyp or segmentation")
        self.classes = []
        if self.name == "polyp":
            self.classes = ["healthy", "polyp"]
        elif self.name == "anatomy":
            self.classes = list(config.get("classes", []))
        if self.name == "anatomy" and (len(set(self.classes)) < 2 or len(self.classes) != len(set(self.classes))):
            raise ValueError("List at least two distinct anatomy classes in a fixed order")
        self.size = int(config["image_size"])
        if self.size < 32:
            raise ValueError("image_size must be at least 32")
        self.model_spec = model_spec(config)

    def select(self, rows, domain, split):
        subset = [r for r in rows if r["domain"] == domain and r["split"] == split]
        if self.name == "segmentation":
            subset = [r for r in subset if r["mask"]]
        else:
            label = "label" if self.name == "polyp" else "anatomy"
            if self.name == "polyp" and any(r.get(label) not in self.classes for r in subset):
                raise ValueError(f"{domain}/{split}: expected healthy/polyp frame labels")
            subset = [r for r in subset if r[label] in self.classes]
            missing = set(self.classes) - {r[label] for r in subset}
            if missing:
                raise ValueError(f"{domain}/{split}: missing {self.name} classes {sorted(missing)}")
        if not subset:
            raise ValueError(f"{domain}/{split}: no labelled {self.name} frames")
        return sorted(subset, key=lambda r: r["sample_id"])

    def target(self, row, geometry):
        if self.name == "anatomy":
            return torch.tensor(self.classes.index(row["anatomy"]))
        if self.name == "polyp":
            return torch.tensor(self.classes.index(row["label"]))
        with Image.open(Path(row["mask"])) as im:
            if (im.height, im.width) != tuple(geometry):
                raise ValueError(f"Mask geometry mismatch: {row['sample_id']}")
            mask = decode_mask(im)
        return torch.from_numpy(mask).unsqueeze(0)

    def model(self, *, initialize=True):
        return build_model(self.model_spec, len(self.classes), initialize=initialize)

    def logits(self, model, batch):
        result = model(TF.normalize(batch, [.485, .456, .406], [.229, .224, .225]))
        return result["out"] if self.name == "segmentation" else result

    def training_pair(self, row, translator, device):
        image = read_image(row).to(device)
        target = self.target(row, image.shape[-2:])
        if translator is not None:
            image = translator(image)
        size = (self.size, self.size)
        if self.name == "segmentation":
            target = F.interpolate(target[None].float(), size=size, mode="nearest")[0]
        return resize(image, size)[0], target

    def loss(self, logits, target):
        if self.name != "segmentation":
            return F.cross_entropy(logits, target)
        return F.binary_cross_entropy_with_logits(logits, target)

    @torch.no_grad()
    def predict(self, model, image):
        logits = self.logits(model, resize(image, (self.size, self.size)))
        if self.name != "segmentation":
            return logits.softmax(1)
        return resize(logits, image.shape[-2:]).sigmoid()
