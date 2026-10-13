"""Frozen official RAE reconstruction and per-class CE examples."""

import os

from src.utils.config import PROJECT_ROOT

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse
from pathlib import Path

from src.evaluation.rae_reconstruction import export_ce_examples, run_rae_reconstruction
from src.models.rae import load_rae
from src.utils.config import load_settings, write_json
from src.utils.files import file_hash
from src.utils.seed import seed_everything

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs/experiments/rae.yaml")
    )
    parser.add_argument("--device", help="Override cuda:0, e.g. cpu")
    parser.add_argument(
        "--examples-only",
        action="store_true",
        help="Add the CE gallery to an existing completed experiment",
    )
    parser.add_argument(
        "--experiment", help="Existing run directory; required for --examples-only"
    )
    args = parser.parse_args()
    config = load_settings(args.config)
    if args.device is not None:
        config["device"] = args.device
    if args.examples_only:
        import json

        output = Path(args.experiment).resolve() if args.experiment else None
        if output is None or not output.is_relative_to(
            (PROJECT_ROOT / "outputs/rae_reconstruction").resolve()
        ):
            parser.error(
                "--examples-only requires --experiment under outputs/rae_reconstruction"
            )
        if json.loads((output / "status.json").read_text())["status"] != "completed":
            parser.error("The existing experiment must be completed")
        if not config.get("ce_examples"):
            parser.error("Config requires ce_examples settings")
        seed_everything(config["seed"])
        model, lock = load_rae(PROJECT_ROOT / config["assets_lock"], config["device"])
        target = export_ce_examples(model, config, output, config["device"])
        write_json(
            target / "provenance.json",
            {
                "assets_lock": lock,
                "gallery_config": config,
                "source_sha256": file_hash(
                    PROJECT_ROOT / "src/evaluation/rae_reconstruction.py"
                ),
                "mode": "visual appendix added without recomputing existing reconstruction metrics",
            },
        )
        print(f"CE gallery: {target}")
    else:
        if args.experiment:
            parser.error("--experiment is only valid with --examples-only")
        run_rae_reconstruction(config)
