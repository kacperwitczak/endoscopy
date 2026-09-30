"""Konfiguracja pipeline'u ładowana z plików YAML.

Konfiguracja jest celowo oparta na prostych dataclassach. YAML opisuje
eksperyment, a kod treningowy nie powinien zawierać ścieżek ani parametrów
konkretnego datasetu zapisanych na stałe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


# Pipeline ma własny katalog projektu, ale korzysta z datasetów znajdujących
# się w głównym repozytorium obok katalogów legacy.
PIPELINE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = PIPELINE_ROOT.parent


@dataclass
class DegradationConfig:
    """Ustawienia syntetycznej degradacji obrazu.

    Degradacja może być przypisana niezależnie do domeny source i target.
    ``probability`` określa prawdopodobieństwo zastosowania transformacji do
    pojedynczego obrazu, a ``probabilities`` zawiera niezależne szanse dla
    konkretnych operacji.
    """

    enabled: bool = False
    probability: float = 1.0
    # Wartości eksperymentów są dziedziczone z configs/degradation_defaults.yaml.
    # Pusty słownik pozwala też tworzyć konfigurację bezpośrednio w Pythonie.
    probabilities: dict[str, float] = field(default_factory=dict)
    mode: str = "augment"
    min_strength: float = 0.5
    max_strength: float = 1.0
    fisheye: bool = True
    capsule_fov: bool = False
    blur: bool = True
    noise: bool = True
    color_cast: bool = True
    downsample: bool = True


@dataclass
class ArtifactRemovalConfig:
    """Ustawienia wykrywania i neutralizacji prostokątnych nakładek.

    Detektor działa niezależnie od nazwy zbioru, dlatego można go włączyć
    osobno dla domeny source lub target. Maska nie jest wejściem generatora:
    określa tylko piksele pomijane w stratach i metrykach.
    """

    enabled: bool = False
    detect_teal: bool = True
    detect_black: bool = True
    min_area_ratio: float = 0.003
    max_area_ratio: float = 0.20
    min_rectangularity: float = 0.12
    black_rectangularity: float = 0.90
    padding_fraction: float = 0.01
    cache_dir: Path = PIPELINE_ROOT / "cache/artifact_removal"


@dataclass
class DomainConfig:
    """Opis jednego datasetu obrazowego.

    ``root`` może wskazywać dowolny katalog, w którym obrazy są przechowywane
    bezpośrednio lub w podkatalogach klas. Nazwa domeny jest identyfikatorem
    eksperymentu, nie nazwą konkretnego datasetu.
    """

    name: str = "domain"
    root: Path = PROJECT_ROOT / "datasets"
    adapter: str | None = None
    image_size: int = 256
    classes: tuple[str, ...] = ()
    exclude_classes: tuple[str, ...] = ()
    max_images: int | None = None
    transforms: list[dict[str, Any]] = field(default_factory=list)
    filters: list[dict[str, Any]] = field(default_factory=list)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    artifact_removal: ArtifactRemovalConfig = field(default_factory=ArtifactRemovalConfig)


@dataclass
class PreprocessingConfig:
    """Modelowo niezależny opis zbiorów przygotowywanych offline."""

    name: str = "preprocessing"
    datasets: dict[str, DomainConfig] = field(default_factory=dict)


@dataclass
class SplitConfig:
    """Deterministyczny podział obrazów domeny."""

    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 42


@dataclass
class DataConfig:
    """Konfiguracja ładowania danych dla eksperymentu."""

    source: DomainConfig = field(
        default_factory=lambda: DomainConfig(
            name="capsule",
            root=PROJECT_ROOT / "datasets/kvasir-capsule-labeled-images/labelled_images",
        )
    )
    mode: str = "unpaired"
    paired_domain: str = "target"
    split: SplitConfig = field(default_factory=SplitConfig)
    target: DomainConfig = field(
        default_factory=lambda: DomainConfig(
            name="hyperkvasir",
            root=PROJECT_ROOT / "datasets/hyper-kvasir-labeled-images (1)/labeled-images",
            exclude_classes=("dyed-lifted-polyps", "dyed-resection-margins"),
        )
    )
    batch_size: int = 4
    num_workers: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    drop_last: bool = False
    seed: int = 42


@dataclass
class ModelConfig:
    """Nazwa modelu i jego parametry specyficzne dla implementacji."""

    name: str = "gan"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class LossConfig:
    """Wspólne i modelowe wagi funkcji strat."""

    gan_weight: float = 1.0
    edge_weight: float = 10.0
    color_weight: float = 2.0
    target_color_weight: float = 1.0
    identity_weight: float = 5.0
    tv_weight: float = 0.01
    reconstruction_weight: float = 0.0
    nce_weight: float = 10.0
    nce_idt_weight: float = 1.0
    nce_temperature: float = 0.07
    num_patches: int = 256
    gan_mode: str = "lsgan"
    edge_mode: str = "blurred_sobel"
    mask_losses: bool = True


@dataclass
class TrainingConfig:
    """Parametry wspólnej pętli treningowej."""

    output_dir: Path = PIPELINE_ROOT / "runs/endo_pipeline"
    epochs: int = 100
    lr: float = 2e-4
    lr_g: float | None = None
    lr_d: float | None = None
    betas: tuple[float, float] = (0.5, 0.999)
    amp: bool = True
    amp_dtype: str = "bf16"
    grad_clip_norm: float = 1.0
    log_every: int = 50
    sample_every: int = 500
    checkpoint_every: int = 1
    resume: Path | None = None
    device: str = "auto"
    seed: int = 42
    compile_model: bool = False
    channels_last: bool = True
    tf32: bool = True


@dataclass
class EvaluationConfig:
    """Parametry próbkowania i raportowania wyników."""

    sample_items: int = 4
    sample_steps: int = 80
    img2img_strength: float = 0.45
    output_dir: Path = PIPELINE_ROOT / "runs/eval_pipeline"


@dataclass
class ExperimentConfig:
    """Kompletna konfiguracja pojedynczego eksperymentu."""

    name: str = "experiment"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    losses: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        """Zwraca konfigurację w formacie gotowym do zapisania jako JSON/YAML."""

        return _stringify(asdict(self))


def load_config(path: Path) -> ExperimentConfig:
    """Ładuje i waliduje eksperyment z pliku YAML.

    Args:
        path: Ścieżka do pliku YAML.

    Returns:
        Zmaterializowana konfiguracja eksperymentu.

    Raises:
        FileNotFoundError: Gdy plik nie istnieje.
        ValueError: Gdy YAML nie zawiera mapy na najwyższym poziomie.
    """

    path = Path(path).resolve()
    raw = _load_yaml_with_inheritance(path)
    config = _from_dict(ExperimentConfig, raw)
    config = resolve_paths(config, path.parent)
    validate_config(config)
    return config


def load_preprocessing_config(path: Path) -> PreprocessingConfig:
    """Wczytuje osobny config preprocessingu bez sekcji modelu i treningu."""

    path = Path(path).resolve()
    raw = _load_yaml_with_inheritance(path)
    datasets_raw = raw.get("datasets")
    if not isinstance(datasets_raw, dict) or not datasets_raw:
        raise ValueError(f"Config preprocessingu musi zawierać niepustą mapę 'datasets': {path}")

    datasets: dict[str, DomainConfig] = {}
    for dataset_name, dataset_raw in datasets_raw.items():
        if not isinstance(dataset_raw, dict):
            raise ValueError(f"Opis datasetu '{dataset_name}' musi być mapą.")
        if "root" not in dataset_raw and "adapter" not in dataset_raw:
            raise ValueError(f"Dataset '{dataset_name}' musi określać 'root' albo 'adapter'.")
        domain_values = dict(dataset_raw)
        domain_values.setdefault("name", str(dataset_name))
        domain = _from_dict(DomainConfig, domain_values)
        if not domain.root.is_absolute():
            domain.root = (PROJECT_ROOT / domain.root).resolve()
        if not domain.artifact_removal.cache_dir.is_absolute():
            domain.artifact_removal.cache_dir = (PIPELINE_ROOT / domain.artifact_removal.cache_dir).resolve()
        _validate_artifact_config(domain)
        datasets[str(dataset_name)] = domain

    return PreprocessingConfig(name=str(raw.get("name", path.stem)), datasets=datasets)


def _load_yaml_with_inheritance(path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Ładuje YAML i scala go z opcjonalnymi plikami bazowymi.

    Pole ``extends`` może wskazywać jeden plik albo listę plików. Ścieżki są
    rozwiązywane względem pliku, w którym występują. Scalanie map jest głębokie:
    eksperyment zmienia tylko te wartości, które definiuje lokalnie, a resztę
    dziedziczy z konfiguracji bazowej.
    """

    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Wykryto cykliczne dziedziczenie konfiguracji: {chain}")
    with path.open("r", encoding="utf-8") as handle:
        current = yaml.safe_load(handle) or {}
    if not isinstance(current, dict):
        raise ValueError(f"Konfiguracja YAML musi być mapą: {path}")

    parent_spec = current.pop("extends", None)
    if parent_spec is None:
        parents: list[str] = []
    elif isinstance(parent_spec, str):
        parents = [parent_spec]
    elif isinstance(parent_spec, list) and all(isinstance(item, str) for item in parent_spec):
        parents = parent_spec
    else:
        raise ValueError(f"Pole 'extends' musi być ścieżką albo listą ścieżek: {path}")

    merged: dict[str, Any] = {}
    next_stack = (*stack, path)
    for parent in parents:
        parent_path = (path.parent / parent).resolve()
        merged = _deep_merge(merged, _load_yaml_with_inheritance(parent_path, next_stack))
    return _deep_merge(merged, current)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Scala mapy rekurencyjnie, zachowując lokalne wartości eksperymentu."""

    result = dict(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def config_from_dict(values: dict[str, Any]) -> ExperimentConfig:
    """Tworzy konfigurację z zapisanej mapy, np. z checkpointu."""

    config = _from_dict(ExperimentConfig, values)
    config = resolve_paths(config, PROJECT_ROOT)
    return validate_and_return(config)


def save_config(config: ExperimentConfig, path: Path) -> None:
    """Zapisuje pełną konfigurację eksperymentu do YAML."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False, allow_unicode=True)


def validate_config(config: ExperimentConfig) -> None:
    """Sprawdza najczęstsze błędy konfiguracyjne przed uruchomieniem GPU."""

    if config.data.batch_size < 1:
        raise ValueError("data.batch_size musi być dodatni.")
    if config.data.num_workers < 0:
        raise ValueError("data.num_workers nie może być ujemne.")
    if config.training.epochs < 1:
        raise ValueError("training.epochs musi być dodatnie.")
    if not 0.0 <= config.data.source.degradation.probability <= 1.0:
        raise ValueError("Prawdopodobieństwo degradacji source musi być w zakresie [0, 1].")
    if not 0.0 <= config.data.target.degradation.probability <= 1.0:
        raise ValueError("Prawdopodobieństwo degradacji target musi być w zakresie [0, 1].")
    allowed_modes = {"off", "augment", "paired", "synthetic_only"}
    for domain in (config.data.source, config.data.target):
        if domain.degradation.mode not in allowed_modes:
            raise ValueError(f"Nieznany tryb degradacji: {domain.degradation.mode}")
        for name, probability in domain.degradation.probabilities.items():
            if not 0.0 <= float(probability) <= 1.0:
                raise ValueError(f"Prawdopodobieństwo degradacji {name} musi być w zakresie [0, 1].")
        if domain.image_size < 32:
            raise ValueError("image_size musi być co najmniej 32.")
        _validate_artifact_config(domain)
    if config.data.mode not in {"unpaired", "paired"}:
        raise ValueError("data.mode musi być 'unpaired' albo 'paired'.")
    if config.data.paired_domain not in {"source", "target"}:
        raise ValueError("data.paired_domain musi być 'source' albo 'target'.")
    if config.data.split.validation_fraction < 0 or config.data.split.test_fraction < 0:
        raise ValueError("Ułamki splitu nie mogą być ujemne.")
    if config.data.split.validation_fraction + config.data.split.test_fraction >= 1:
        raise ValueError("Suma validation_fraction i test_fraction musi być mniejsza od 1.")


def _validate_artifact_config(domain: DomainConfig) -> None:
    """Sprawdza progi detektora używane przez trening i preprocessing offline."""

    artifact = domain.artifact_removal
    if not 0.0 <= artifact.min_area_ratio < artifact.max_area_ratio <= 1.0:
        raise ValueError("artifact_removal.min_area_ratio/max_area_ratio muszą spełniać 0 <= min < max <= 1.")
    if not 0.0 <= artifact.min_rectangularity <= 1.0 or not 0.0 <= artifact.black_rectangularity <= 1.0:
        raise ValueError("Progi rectangularity muszą być w zakresie [0, 1].")
    if not 0.0 <= artifact.padding_fraction <= 0.1:
        raise ValueError("artifact_removal.padding_fraction musi być w zakresie [0, 0.1].")
def validate_and_return(config: ExperimentConfig) -> ExperimentConfig:
    """Waliduje i zwraca konfigurację, ułatwiając użycie w kodzie fluent."""

    validate_config(config)
    return config


def resolve_paths(config: ExperimentConfig, _config_dir: Path) -> ExperimentConfig:
    """Rozwiązuje dataset względem repozytorium, a wyniki względem pipeline'u."""

    for value in (
        config.data.source,
        config.data.target,
    ):
        if not value.root.is_absolute():
            value.root = (PROJECT_ROOT / value.root).resolve()
        if not value.artifact_removal.cache_dir.is_absolute():
            value.artifact_removal.cache_dir = (PIPELINE_ROOT / value.artifact_removal.cache_dir).resolve()
    for owner, field_name in (
        (config.training, "output_dir"),
        (config.training, "resume"),
        (config.evaluation, "output_dir"),
    ):
        path = getattr(owner, field_name)
        if path is not None and not path.is_absolute():
            setattr(owner, field_name, (PIPELINE_ROOT / path).resolve())
    return config


def _from_dict(cls: type[Any], values: dict[str, Any]) -> Any:
    """Rekurencyjnie mapuje YAML na dataclass, ignorując nieznane pola."""

    if not is_dataclass(cls):
        return values
    known = {item.name: item for item in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in values.items():
        item = known.get(key)
        if item is None:
            continue
        if key in {"source", "target"} and isinstance(value, dict):
            kwargs[key] = _from_dict(DomainConfig, value)
        elif key == "degradation" and isinstance(value, dict):
            kwargs[key] = _from_dict(DegradationConfig, value)
        elif key == "artifact_removal" and isinstance(value, dict):
            kwargs[key] = _from_dict(ArtifactRemovalConfig, value)
        elif key == "model" and isinstance(value, dict):
            kwargs[key] = _from_dict(ModelConfig, value)
        elif key == "losses" and isinstance(value, dict):
            kwargs[key] = _from_dict(LossConfig, value)
        elif key == "training" and isinstance(value, dict):
            kwargs[key] = _from_dict(TrainingConfig, value)
        elif key == "evaluation" and isinstance(value, dict):
            kwargs[key] = _from_dict(EvaluationConfig, value)
        elif key == "data" and isinstance(value, dict):
            kwargs[key] = _from_dict(DataConfig, value)
        elif key == "split" and isinstance(value, dict):
            kwargs[key] = _from_dict(SplitConfig, value)
        elif key in {"classes", "exclude_classes"} and isinstance(value, list):
            kwargs[key] = tuple(value)
        elif key == "betas" and isinstance(value, list):
            kwargs[key] = tuple(value)
        elif key in {"root", "output_dir", "resume", "cache_dir"} and value is not None:
            kwargs[key] = Path(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _stringify(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_stringify(item) for item in value]
    if isinstance(value, list):
        return [_stringify(item) for item in value]
    if isinstance(value, dict):
        return {key: _stringify(item) for key, item in value.items()}
    return value
