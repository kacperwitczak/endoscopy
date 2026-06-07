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
    batch_size: int = 8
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
class DiffusionConfig:
    timesteps: int = 1000
    sample_steps: int = 80
    img2img_strength: float = 0.45
    beta_start: float = 1e-4
    beta_end: float = 0.02
    base_channels: int = 64
    res_blocks: int = 2


@dataclass
class TrainConfig:
    output_dir: Path = PROJECT_ROOT / "runs/endo_diffusion_translate"
    epochs: int = 100
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.999)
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
class SyntheticDegradationConfig:
    enabled: bool = False
    use_rgb_condition: bool = True
    min_strength: float = 0.5
    max_strength: float = 1.0
    fisheye: bool = True
    capsule_fov: bool = False
    blur: bool = True
    noise: bool = True
    color_cast: bool = True
    downsample: bool = True


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    synthetic_degradation: SyntheticDegradationConfig = field(default_factory=SyntheticDegradationConfig)

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


def _stringify_paths(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _stringify_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stringify_paths(v) for v in value]
    return value
