from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    capsule_root: Path = PROJECT_ROOT / "datasets/kvasir-capsule-labeled-images/labelled_images"
    classical_root: Path = PROJECT_ROOT / "datasets/hyper-kvasir-labeled-images (1)/labeled-images"
    image_size: int = 256
    batch_size: int = 4
    num_workers: int = 4
    max_source_images: int | None = None
    max_target_images: int | None = None
    source_classes: tuple[str, ...] = ()
    target_classes: tuple[str, ...] = ()
    target_exclude_classes: tuple[str, ...] = ("dyed-lifted-polyps", "dyed-resection-margins")
    use_edge_condition: bool = True
    use_mask_condition: bool = True
    use_depth_condition: bool = False


@dataclass
class ModelConfig:
    generator_in_channels: int = 5
    generator_out_channels: int = 3
    generator_base_channels: int = 64
    generator_res_blocks: int = 4
    discriminator_in_channels: int = 3
    discriminator_base_channels: int = 64
    use_spectral_norm: bool = True


@dataclass
class LossConfig:
    gan_weight: float = 1.0
    edge_weight: float = 10.0
    edge_mode: str = "blurred_sobel"
    color_weight: float = 2.0
    target_color_weight: float = 1.0
    identity_weight: float = 5.0
    tv_weight: float = 0.01
    dino_weight: float = 0.0
    mask_losses: bool = True
    gan_mode: str = "lsgan"
    dino_model_id: str = "facebook/dinov2-small"


@dataclass
class TrainConfig:
    output_dir: Path = PROJECT_ROOT / "runs/endo_translate"
    epochs: int = 100
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: tuple[float, float] = (0.5, 0.999)
    seed: int = 42
    amp: bool = True
    grad_clip_norm: float = 1.0
    log_every: int = 50
    sample_every: int = 500
    sample_items: int = 4
    checkpoint_every: int = 1
    resume: Path | None = None
    device: str = "auto"


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    losses: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        return _stringify_paths(raw)


def _stringify_paths(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _stringify_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stringify_paths(v) for v in value]
    return value


def condition_channels(data: DataConfig) -> int:
    channels = 3
    if data.use_edge_condition:
        channels += 1
    if data.use_mask_condition:
        channels += 1
    if data.use_depth_condition:
        channels += 1
    return channels
