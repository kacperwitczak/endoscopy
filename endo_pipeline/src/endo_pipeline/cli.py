"""Prosty CLI do uruchamiania eksperymentów z YAML."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config, load_preprocessing_config
from .evaluation import evaluate_by_class
from .inference import translate_image
from .models.registry import MODEL_REGISTRY
from .preprocessing import preprocess_artifacts
from .training.diffusion import DiffusionTrainer
from .training.gan import GANTrainer


def build_parser() -> argparse.ArgumentParser:
    """Buduje parser komend ``train`` i ``list-models``."""

    parser = argparse.ArgumentParser(description="Modularny pipeline translacji endoskopowej.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Uruchom trening z konfiguracji YAML.")
    train.add_argument("--config", type=Path, required=True)
    preprocess = subparsers.add_parser("preprocess-artifacts", help="Jednorazowo usuń prostokątne nakładki i zbuduj cache.")
    preprocess.add_argument("--config", type=Path, required=True)
    preprocess.add_argument("--dataset", action="append", help="Nazwa datasetu z configu; można podać kilka razy.")
    preprocess.add_argument("--force", action="store_true", help="Przelicz cache także dla aktualnych wpisów.")
    infer = subparsers.add_parser("infer", help="Przetłumacz pojedynczy obraz.")
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    evaluate = subparsers.add_parser("evaluate", help="Utwórz ewaluację per klasa.")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--samples-per-class", type=int, default=8)
    evaluate.add_argument(
        "--domain",
        choices=("all", "kvasircapsule", "hyperkvasir"),
        default="all",
        help="Domena do ewaluacji; dla GAN/CUT/FastCUT domyślnie obie domeny osobno.",
    )
    subparsers.add_parser("list-models", help="Wyświetl zarejestrowane modele.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Uruchamia CLI."""

    args = build_parser().parse_args(argv)
    if args.command == "list-models":
        for name in sorted(MODEL_REGISTRY):
            print(name)
        return
    if args.command == "infer":
        translate_image(args.checkpoint, args.input, args.output)
        print(f"Obraz zapisany w: {args.output}")
        return
    if args.command == "preprocess-artifacts":
        config = load_preprocessing_config(args.config)
        results = preprocess_artifacts(config, dataset_selection=args.dataset, force=args.force)
        for dataset, stats in results.items():
            if not stats["enabled"]:
                print(f"{dataset}: preprocessing wyłączony w konfiguracji.")
                continue
            print(
                f"{dataset}: obrazów={stats['images']}, nowych={stats['processed']}, "
                f"z cache={stats['reused']}, wykryte artefakty={stats['detected']}"
            )
        return
    if args.command == "evaluate":
        report = evaluate_by_class(args.checkpoint, args.output_dir, args.samples_per_class, domain=args.domain)
        print(f"Raport zapisany w: {report}")
        return
    config = load_config(args.config)
    if config.model.name in {"gan", "cut", "fastcut"}:
        run_dir = GANTrainer(config).train()
    elif config.model.name in {"diffusion_target", "diffusion_restoration"}:
        run_dir = DiffusionTrainer(config).train()
    else:
        raise ValueError(f"Brak trainera dla modelu: {config.model.name}")
    print(f"Eksperyment zapisany w: {run_dir}")
