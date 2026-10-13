"""Two-epoch synthetic training, validation selection and exact epoch-boundary resume."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import shutil
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image

from src.training.trainer import train
from src.utils.checkpoints import read_checkpoint
from src.utils.config import PROJECT_ROOT, load_settings, write_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        help="Optional experiment architecture; data remain synthetic fixtures",
    )
    args = parser.parse_args()
    experiment = load_settings(args.config) if args.config else None
    root = PROJECT_ROOT / "outputs/smoke/synthetic"
    root /= "trainer_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split_index, name in enumerate(("train", "validation", "test")):
        records = []
        for domain in ("CE", "ENDO"):
            for i in range(2):
                path = root / f"{name}_{domain}_{i}.png"
                yy, xx = np.mgrid[:256, :256]
                array = np.stack(
                    (
                        (xx + i * 20 + split_index * 40) % 256,
                        (yy + i * 30 + split_index * 10) % 256,
                        ((xx + yy) // 2 + (30 if domain == "ENDO" else 0)) % 256,
                    ),
                    axis=2,
                ).astype(np.uint8)
                Image.fromarray(array).save(path)
                records.append(
                    {
                        "path": str(path),
                        "domain": domain,
                        "patient_id": f"synthetic_{name}_{i}",
                        "video_id": f"synthetic_{name}_{i}",
                        "synthetic": True,
                        "label": "synthetic-pattern",
                    }
                )
        splits[name] = records
    manifest = root / "splits.json"
    write_json(manifest, {"purpose": "synthetic_integration_test", "splits": splits})
    config = {
        "name": "synthetic_trainer",
        "model": "cut",
        "seed": 42,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "splits": str(manifest.relative_to(PROJECT_ROOT)),
        "preprocessing": {"size": 256, "max_crop_fraction": 0.03},
        "batch_size": 1,
        "workers": 0,
        "epochs": 2,
        "sample_every": 1,
        "save_every": 1,
        "max_loss": 1e5,
        "upstream": {"batch_size": 1, "n_epochs": 1, "n_epochs_decay": 1},
        "losses": {},
        "development_only": True,
    }
    if experiment:
        experiment.update(
            config
            | {"name": "synthetic_" + experiment["name"], "model": experiment["model"]}
        )
        experiment["upstream"] = {
            **load_settings(args.config).get("upstream", {}),
            **config["upstream"],
        }
        experiment.update(
            sample_count=2, sample_every_steps=1, validation_batch_size=1, log_every=1
        )
        experiment.pop("exploratory_only", None)
        experiment.pop("train_selection", None)
        config = experiment
    run = train(config)
    final = read_checkpoint(run / "checkpoints/latest.pt")
    # Preserve the original history and finals, then resume epoch one into an isolated run.
    resumed = run.parent / (run.name + "_resume")
    (resumed / "checkpoints").mkdir(parents=True)
    shutil.copyfile(run / "checkpoints/epoch_001.pt", resumed / "checkpoints/latest.pt")
    train(config, resumed / "checkpoints/latest.pt")
    restored = read_checkpoint(resumed / "checkpoints/latest.pt")
    for network, values in final["networks"].items():
        for key, value in values.items():
            torch.testing.assert_close(
                value, restored["networks"][network][key], rtol=0, atol=0
            )
    if restored["step"] != final["step"]:
        raise AssertionError("Step count differs after resume")
    repeated_run = train(config)
    repeated = read_checkpoint(repeated_run / "checkpoints/latest.pt")
    for network, values in final["networks"].items():
        for key, value in values.items():
            torch.testing.assert_close(
                value, repeated["networks"][network][key], rtol=0, atol=0
            )
    write_json(
        root / "trainer_result.json",
        {
            "passed": True,
            "clinical_experiment": False,
            "run": str(run),
            "resumed_run": str(resumed),
            "repeated_run": str(repeated_run),
            "checkpoint_resume": "exact",
            "same_seed_repeat": "exact",
            "epochs": 2,
            "steps": final["step"],
        },
    )
