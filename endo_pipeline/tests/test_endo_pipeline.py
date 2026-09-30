"""Testy kontraktów nowego pipeline'u bez uruchamiania pełnego treningu."""

from pathlib import Path

import torch
from PIL import Image, ImageDraw

from endo_pipeline.config import (
    ArtifactRemovalConfig,
    DegradationConfig,
    DomainConfig,
    ExperimentConfig,
    PreprocessingConfig,
    config_from_dict,
    load_config,
    load_preprocessing_config,
)
from endo_pipeline.data.artifact_cache import cache_layout
from endo_pipeline.data import PairedRestorationDataModule, UnpairedDataModule
from endo_pipeline.data.conditions import build_condition
from endo_pipeline.data.degradation import SyntheticCapsuleDegradation
from endo_pipeline.data.datasets import DomainDataset
from endo_pipeline.preprocessing import preprocess_artifacts


def _write_images(root: Path, count: int, label: str) -> None:
    directory = root / label
    directory.mkdir(parents=True)
    for index in range(count):
        image = Image.new("RGB", (24, 20), (20 + index, 60, 100))
        image.save(directory / f"image_{index}.png")


def test_condition_shape_and_range() -> None:
    image = torch.zeros(3, 32, 32)
    condition = build_condition(image)
    assert condition.shape == (5, 32, 32)
    assert torch.isfinite(condition).all()


def test_degradation_supports_single_and_batched_images() -> None:
    transform = SyntheticCapsuleDegradation(DegradationConfig(enabled=True, probability=1.0))
    single = transform(torch.zeros(3, 32, 32))
    batch = transform(torch.zeros(2, 3, 32, 32))
    assert single.shape == (3, 32, 32)
    assert batch.shape == (2, 3, 32, 32)
    assert single.min() >= -1.0 and single.max() <= 1.0


def test_degradation_can_skip_every_operation_independently() -> None:
    operation_names = (
        "fisheye",
        "capsule_fov",
        "blur",
        "noise",
        "color_cast",
        "downsample",
    )
    config = DegradationConfig(
        enabled=True,
        probability=1.0,
        capsule_fov=True,
        probabilities={name: 0.0 for name in operation_names},
    )
    image = torch.rand(2, 3, 32, 32) * 2.0 - 1.0

    result = SyntheticCapsuleDegradation(config)(image)

    assert torch.equal(result, image)


def test_unpaired_epoch_uses_larger_loader(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _write_images(source, 2, "class_a")
    _write_images(target, 5, "class_b")
    config = ExperimentConfig()
    config.data.batch_size = 1
    config.data.num_workers = 0
    config.data.split.validation_fraction = 0.0
    config.data.split.test_fraction = 0.0
    config.data.source = DomainConfig(name="source", root=source, image_size=32)
    config.data.target = DomainConfig(name="target", root=target, image_size=32)
    module = UnpairedDataModule(config.data, training=True)
    batches = list(module.train_batches())
    assert len(batches) == max(len(module.source_loader), len(module.target_loader))
    assert len(batches) == 5


def test_paired_restoration_keeps_clean_target(tmp_path: Path) -> None:
    target = tmp_path / "target"
    _write_images(target, 2, "class_a")
    domain = DomainConfig(
        name="target",
        root=target,
        image_size=32,
        degradation=DegradationConfig(enabled=True, mode="paired", probability=1.0),
    )
    config = ExperimentConfig()
    config.data.batch_size = 1
    config.data.num_workers = 0
    config.data.target = domain
    module = PairedRestorationDataModule(config.data)
    batch = next(module.train_batches())
    assert batch["input"].shape == batch["target"].shape
    assert batch["input_condition"].shape[1] == 5


def test_config_from_dict_converts_nested_values() -> None:
    config = config_from_dict(
        {
            "model": {"name": "fastcut", "params": {"base_channels": 8}},
            "data": {"batch_size": 2, "source": {"name": "other", "root": "datasets"}},
        }
    )
    assert config.model.name == "fastcut"
    assert config.model.params["base_channels"] == 8
    assert config.data.batch_size == 2


def test_experiment_inherits_shared_degradation_probabilities() -> None:
    config_path = Path(__file__).parents[1] / "configs/experiments/fastcut_synthetic.yaml"

    config = load_config(config_path)

    assert config.data.source.degradation.probabilities["blur"] == 0.60
    assert config.data.source.degradation.probabilities["downsample"] == 0.30
    assert config.data.target.degradation.probabilities["noise"] == 0.50


def test_fastcut_unpaired_experiment_disables_synthetic_degradation() -> None:
    config_path = Path(__file__).parents[1] / "configs/experiments/fastcut_unpaired.yaml"

    config = load_config(config_path)

    assert config.data.mode == "unpaired"
    assert config.model.name == "fastcut"
    assert config.data.source.degradation.enabled is False
    assert config.data.target.degradation.enabled is False


def test_artifact_preprocessing_is_cached_and_used_by_dataset(tmp_path: Path) -> None:
    root = tmp_path / "target"
    image_dir = root / "class_a"
    image_dir.mkdir(parents=True)
    image = Image.new("RGB", (64, 64), (120, 80, 60))
    ImageDraw.Draw(image).rectangle((0, 46, 23, 63), fill=(20, 200, 180))
    image.save(image_dir / "with_panel.png")

    config = ExperimentConfig()
    config.data.split.validation_fraction = 0.0
    config.data.split.test_fraction = 0.0
    config.data.target = DomainConfig(
        name="target",
        root=root,
        image_size=32,
        artifact_removal=ArtifactRemovalConfig(enabled=True, cache_dir=tmp_path / "artifact_cache"),
    )

    preprocessing_config = PreprocessingConfig(datasets={"hyperkvasir": config.data.target})
    first = preprocess_artifacts(preprocessing_config)
    second = preprocess_artifacts(preprocessing_config)
    sample = DomainDataset(config.data.target, split="train", split_config=config.data.split)[0]

    assert first["hyperkvasir"]["processed"] == 1
    assert first["hyperkvasir"]["detected"] == 1
    assert second["hyperkvasir"]["processed"] == 0
    assert second["hyperkvasir"]["reused"] == 1
    assert sample["artifact_detected"] is True
    assert sample["loss_mask"].shape == (1, 32, 32)
    assert torch.any(sample["loss_mask"] == 0)


def test_preprocessing_cache_is_shared_with_paired_gan_config() -> None:
    project_root = Path(__file__).parents[1]
    experiment = load_config(project_root / "configs/experiments/gan_synthetic_paired.yaml")
    fastcut = load_config(project_root / "configs/experiments/fastcut_hyperkvasir_restoration.yaml")
    preprocessing = load_preprocessing_config(project_root / "configs/preprocessing/hyperkvasir_artifacts.yaml")

    experiment_cache, _ = cache_layout(experiment.data.target)
    fastcut_cache, _ = cache_layout(fastcut.data.target)
    preprocessing_cache, _ = cache_layout(preprocessing.datasets["hyperkvasir"])

    assert experiment_cache == preprocessing_cache
    assert fastcut.data.target.artifact_removal.enabled is True
    assert fastcut_cache == preprocessing_cache
