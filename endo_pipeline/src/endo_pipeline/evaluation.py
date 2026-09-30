"""Wspólna, lekka ewaluacja wizualna i strukturalna."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from .config import ExperimentConfig
from .data import DomainDataset
from .data.conditions import soft_edge_map
from .inference import load_experiment_from_checkpoint, sample_diffusion
from .losses import masked_l1
from .models import DDPMScheduler, build_model
from .training.utils import resolve_device


def evaluate_by_class(
    checkpoint_path: Path,
    output_dir: Path,
    samples_per_class: int = 8,
    seed: int = 42,
    domain: str = "all",
) -> Path:
    """Tworzy grid source/condition/fake dla każdej klasy source datasetu."""

    random.seed(seed)
    device = resolve_device("auto")
    config, checkpoint = load_experiment_from_checkpoint(checkpoint_path, device)
    if config.model.name in {"gan", "cut", "fastcut"}:
        return _evaluate_gan_by_domain(config, checkpoint, output_dir, samples_per_class, device, domain)
    source_config = replace(config.data.source, image_size=config.data.target.image_size) if config.model.name.startswith("diffusion") else config.data.source
    dataset = DomainDataset(source_config, training=False, split="test", split_config=config.data.split)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_dir = output_dir / "by_class"
    class_dir.mkdir(parents=True, exist_ok=True)
    by_class: dict[str, list[int]] = {}
    for index, path in enumerate(dataset.paths):
        by_class.setdefault(path.parent.name, []).append(index)
    model = build_model(config)
    if isinstance(model, tuple):
        generator = model[0].to(device).eval()
        generator.load_state_dict(checkpoint["generator"])
        denoiser = None
        scheduler = None
    else:
        generator = None
        denoiser = model.to(device).eval()
        denoiser.load_state_dict(checkpoint["denoiser"])
        params = config.model.params
        scheduler = DDPMScheduler(
            timesteps=int(params.get("timesteps", 1000)),
            beta_start=float(params.get("beta_start", 1e-4)),
            beta_end=float(params.get("beta_end", 0.02)),
        ).to(device)
    rows = []
    all_edge: list[float] = []
    all_l1: list[float] = []
    for class_name, indices in sorted(by_class.items()):
        selected = random.sample(indices, min(samples_per_class, len(indices)))
        samples = [dataset[index] for index in selected]
        source = torch.stack([sample["image"] for sample in samples]).to(device)
        condition = torch.stack([sample["condition"] for sample in samples]).to(device)
        valid_mask = torch.stack([sample["loss_mask"] for sample in samples]).to(device)
        with torch.no_grad():
            if generator is not None:
                fake = generator(condition)
            else:
                control = condition if config.model.name == "diffusion_restoration" else None
                if control is not None:
                    expected = int(config.model.params.get("control_channels", control.shape[1]))
                    control = control if expected == control.shape[1] else control[:, 3:]
                fake = sample_diffusion(denoiser, scheduler, source, control, config.evaluation.sample_steps, config.evaluation.img2img_strength)
        condition_vis = condition[:, 3:4].repeat(1, 3, 1, 1) if condition.shape[1] > 3 else source
        grid = make_grid(torch.cat([_unit(source), condition_vis.clamp(0, 1), _unit(fake)], dim=0), nrow=len(selected), padding=2)
        safe = "".join(char.lower() if char.isalnum() else "_" for char in class_name).strip("_")
        path = class_dir / f"{safe}.png"
        save_image(grid, path)
        edge_consistency = float(masked_l1(soft_edge_map(source), soft_edge_map(fake), valid_mask).detach().cpu())
        input_l1 = float(masked_l1(source, fake, valid_mask).detach().cpu())
        all_edge.append(edge_consistency)
        all_l1.append(input_l1)
        rows.append(
            {
                "class": class_name,
                "count": len(selected),
                "artifact_detected_samples": sum(bool(sample["artifact_detected"]) for sample in samples),
                "grid": str(path),
                "edge_consistency": edge_consistency,
                "input_l1": input_l1,
            }
        )
    report = output_dir / "by_class_metrics.json"
    report.write_text(
        json.dumps(
            {
                "model": config.model.name,
                "edge_consistency": sum(all_edge) / len(all_edge) if all_edge else None,
                "input_l1": sum(all_l1) / len(all_l1) if all_l1 else None,
                "classes": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return report


def _evaluate_gan_by_domain(
    config: ExperimentConfig,
    checkpoint: dict,
    output_dir: Path,
    samples_per_class: int,
    device: torch.device,
    selected_domain: str,
) -> Path:
    """Ewaluuje GAN/CUT/FastCUT osobno dla Capsule i Hyper-Kvasir.

    Ścieżki są łączone z obu konfiguracji domen i deduplikowane. Dzięki temu
    działa zarówno konfiguracja z osobnymi rootami, jak i starsza konfiguracja
    z jednym rootem ``datasets`` zawierającym oba zbiory.
    """

    if selected_domain not in {"all", "kvasircapsule", "hyperkvasir"}:
        raise ValueError(f"Nieznana domena ewaluacji: {selected_domain}")
    built = build_model(config)
    if not isinstance(built, tuple):
        raise ValueError("Checkpoint GAN/CUT/FastCUT powinien zawierać generator i discriminator.")
    generator = built[0].to(device).eval()
    generator.load_state_dict(checkpoint["generator"])

    domain_samples: dict[str, list[tuple[DomainDataset, int]]] = {}
    seen_paths: set[str] = set()
    for domain_config in (config.data.source, config.data.target):
        dataset = DomainDataset(domain_config, training=False, split="test", split_config=config.data.split)
        for index, path in enumerate(dataset.paths):
            resolved = str(Path(path).resolve()).lower()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            dataset_name = _dataset_family(Path(path), domain_config.name)
            domain_samples.setdefault(dataset_name, []).append((dataset, index))

    output_dir.mkdir(parents=True, exist_ok=True)
    report_rows: list[dict[str, object]] = []
    for dataset_name, entries in sorted(domain_samples.items()):
        if selected_domain != "all" and dataset_name != selected_domain:
            continue
        class_entries: dict[str, list[tuple[DomainDataset, int]]] = {}
        for dataset, index in entries:
            class_name = Path(dataset.paths[index]).parent.name
            class_entries.setdefault(class_name, []).append((dataset, index))
        domain_dir = output_dir / dataset_name
        class_dir = domain_dir / "by_class"
        class_dir.mkdir(parents=True, exist_ok=True)
        domain_l1: list[float] = []
        domain_edge: list[float] = []
        domain_detected = 0
        domain_sample_count = 0
        for class_name, candidates in sorted(class_entries.items()):
            selected = random.sample(candidates, min(samples_per_class, len(candidates)))
            samples = [dataset[index] for dataset, index in selected]
            source = torch.stack([sample["image"] for sample in samples]).to(device)
            condition = torch.stack([sample["condition"] for sample in samples]).to(device)
            valid_mask = torch.stack([sample["loss_mask"] for sample in samples]).to(device)
            with torch.no_grad():
                fake = generator(condition)
            condition_vis = condition[:, 3:4].repeat(1, 3, 1, 1) if condition.shape[1] > 3 else source
            grid = make_grid(torch.cat([_unit(source), condition_vis.clamp(0, 1), _unit(fake)], dim=0), nrow=len(selected), padding=2)
            safe = "".join(char.lower() if char.isalnum() else "_" for char in class_name).strip("_")
            grid_path = class_dir / f"{safe}.png"
            save_image(grid, grid_path)
            edge_difference = float(masked_l1(soft_edge_map(source), soft_edge_map(fake), valid_mask).detach().cpu())
            input_l1 = float(masked_l1(source, fake, valid_mask).detach().cpu())
            detected_count = sum(bool(sample["artifact_detected"]) for sample in samples)
            domain_detected += detected_count
            domain_sample_count += len(samples)
            domain_edge.append(edge_difference)
            domain_l1.append(input_l1)
            report_rows.append(
                {
                    "domain": dataset_name,
                    "class": class_name,
                    "count": len(selected),
                    "artifact_detected_samples": detected_count,
                    "grid": str(grid_path),
                    "edge_consistency": edge_difference,
                    "input_l1": input_l1,
                }
            )

        (domain_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "domain": dataset_name,
                    "artifact_detected_samples": domain_detected,
                    "evaluated_samples": domain_sample_count,
                    "edge_consistency": sum(domain_edge) / len(domain_edge) if domain_edge else None,
                    "input_l1": sum(domain_l1) / len(domain_l1) if domain_l1 else None,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    if not report_rows:
        raise ValueError(f"Nie znaleziono obrazów dla domeny: {selected_domain}")
    report = output_dir / "by_domain_metrics.json"
    report.write_text(
        json.dumps({"model": config.model.name, "selected_domain": selected_domain, "classes": report_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def _dataset_family(path: Path, fallback: str) -> str:
    """Rozpoznaje rodzinę datasetu na podstawie nazwy ścieżki."""

    normalized = str(path).lower().replace("_", "-")
    if "capsule" in normalized:
        return "kvasircapsule"
    if "hyper-kvasir" in normalized or "hyperkvasir" in normalized:
        return "hyperkvasir"
    fallback_normalized = fallback.lower().replace("_", "-")
    if "capsule" in fallback_normalized:
        return "kvasircapsule"
    if "hyper" in fallback_normalized:
        return "hyperkvasir"
    return fallback_normalized.replace("-", "_")


def _unit(image: torch.Tensor) -> torch.Tensor:
    """Konwertuje tensor obrazu z ``[-1, 1]`` do ``[0, 1]``."""

    return (image.clamp(-1, 1) + 1.0) * 0.5
