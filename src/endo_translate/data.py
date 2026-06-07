from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from .config import DataConfig
from .utils import list_images, pil_load_rgb


@dataclass(frozen=True)
class DomainSample:
    image: torch.Tensor
    condition: torch.Tensor
    path: str
    label: str


def _resize_square(image: Image.Image, size: int, interpolation=Image.Resampling.BICUBIC) -> Image.Image:
    return image.resize((size, size), interpolation)


def _to_normalized_tensor(image: Image.Image) -> torch.Tensor:
    tensor = TF.to_tensor(image)
    return tensor * 2.0 - 1.0


def _to_unit_tensor(image: torch.Tensor) -> torch.Tensor:
    return (image + 1.0) * 0.5


def field_mask(image: torch.Tensor, threshold: float = 0.045) -> torch.Tensor:
    rgb = _to_unit_tensor(image).unsqueeze(0)
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    mask = (gray > threshold).float()
    mask = F.max_pool2d(mask, kernel_size=9, stride=1, padding=4)
    inv = F.max_pool2d(1.0 - mask, kernel_size=7, stride=1, padding=3)
    mask = 1.0 - inv
    return mask.squeeze(0)


def soft_edge_map(image: torch.Tensor) -> torch.Tensor:
    rgb = _to_unit_tensor(image).unsqueeze(0)
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device)
    sobel_y = sobel_x.t()
    weight_x = sobel_x.view(1, 1, 3, 3)
    weight_y = sobel_y.view(1, 1, 3, 3)
    gx = F.conv2d(gray, weight_x, padding=1)
    gy = F.conv2d(gray, weight_y, padding=1)
    edge = torch.sqrt(gx.square() + gy.square() + 1e-8)
    edge = edge / edge.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return edge.squeeze(0)


def build_condition(image: torch.Tensor, cfg: DataConfig) -> torch.Tensor:
    channels = [image]
    if cfg.use_edge_condition:
        channels.append(soft_edge_map(image))
    if cfg.use_mask_condition:
        channels.append(field_mask(image))
    if cfg.use_depth_condition:
        # Placeholder proxy for geometry when no differentiable depth preprocessor is available.
        channels.append(1.0 - soft_edge_map(image))
    return torch.cat(channels, dim=0)


class EndoscopyImageFolder(Dataset):
    def __init__(
        self,
        root: Path,
        cfg: DataConfig,
        classes: tuple[str, ...] = (),
        exclude_classes: tuple[str, ...] = (),
        max_images: int | None = None,
        training: bool = True,
    ) -> None:
        self.root = Path(root)
        self.cfg = cfg
        self.training = training
        self.paths = list_images(self.root, classes, exclude_classes)
        if not self.paths:
            raise FileNotFoundError(f"No images found under {self.root}")
        if max_images is not None:
            self.paths = self.paths[:max_images]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> DomainSample:
        path = self.paths[index]
        image = pil_load_rgb(path)
        image = _resize_square(image, self.cfg.image_size)
        if self.training and random.random() < 0.5:
            image = TF.hflip(image)
        tensor = _to_normalized_tensor(image)
        condition = build_condition(tensor, self.cfg)
        return DomainSample(
            image=tensor,
            condition=condition,
            path=str(path),
            label=path.parent.name,
        )


class UnpairedEndoscopyDataset(Dataset):
    def __init__(self, cfg: DataConfig, training: bool = True) -> None:
        self.source = EndoscopyImageFolder(
            root=cfg.capsule_root,
            cfg=cfg,
            classes=cfg.source_classes,
            max_images=cfg.max_source_images,
            training=training,
        )
        self.target = EndoscopyImageFolder(
            root=cfg.classical_root,
            cfg=cfg,
            classes=cfg.target_classes,
            exclude_classes=cfg.target_exclude_classes,
            max_images=cfg.max_target_images,
            training=training,
        )
        self.training = training

    def __len__(self) -> int:
        return max(len(self.source), len(self.target))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | list[str]]:
        source = self.source[index % len(self.source)]
        target_index = random.randrange(len(self.target)) if self.training else index % len(self.target)
        target = self.target[target_index]
        return {
            "source": source.image,
            "source_condition": source.condition,
            "target": target.image,
            "target_condition": target.condition,
            "source_path": source.path,
            "target_path": target.path,
            "source_label": source.label,
            "target_label": target.label,
        }


def build_dataloader(cfg: DataConfig, training: bool = True) -> DataLoader:
    dataset = UnpairedEndoscopyDataset(cfg, training=training)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=training,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=training,
    )
