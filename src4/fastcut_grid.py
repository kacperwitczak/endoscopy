"""Train a 2x2 FastCUT grid, then compare it in one matched CE benchmark."""

import argparse
import json
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .paths import REPO, SRC4, output_path, sha256


VARIANTS = {
    "fastcut_128_weak": (128, 0.50, 0.70),
    "fastcut_128_strong": (128, 0.70, 1.00),
    "fastcut_256_weak": (256, 0.50, 0.70),
    "fastcut_256_strong": (256, 0.70, 1.00),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2), encoding="utf-8")
    staging.replace(path)


def prepare_configs(root):
    template = SRC4 / "configs/train_june_control.yaml"
    base = yaml.safe_load(template.read_text(encoding="utf-8"))
    for key in ("manifest", "telea_cache"):
        base["data"][key] = str((template.parent / base["data"][key]).resolve())
    base["device"] = "cuda:0"
    base["training"].update(epochs=15, batch_size=8)
    base["models"] = {"fastcut": {"options": base["models"]["fastcut"]["options"]}}
    configs = {}
    for variant, (size, minimum, maximum) in VARIANTS.items():
        work = root / variant
        work.mkdir()
        config = deepcopy(base)
        config["output"] = str(work / "training")
        config["data"]["image_size"] = size
        config["data"]["degradation"].update(min_strength=minimum, max_strength=maximum)
        path = work / "train.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        configs[variant] = path
    return Path(base["data"]["manifest"]), configs


def completed_checkpoint(variant_dir, epochs):
    runs = list((variant_dir / "training/fastcut").glob("*/history.json"))
    if len(runs) != 1:
        raise RuntimeError(f"Expected one FastCUT history in {variant_dir}")
    history = json.loads(runs[0].read_text(encoding="utf-8"))
    checkpoint = runs[0].parent / "best.pt"
    if [record["epoch"] for record in history] != list(range(1, epochs + 1)) or not checkpoint.is_file():
        raise RuntimeError(f"Incomplete FastCUT run in {variant_dir}")
    return checkpoint


def benchmark_grid(manifest, checkpoints, destination, config):
    import torch

    from .capsule_pilot import run

    torch.set_num_threads(4)
    report_path = run(manifest, checkpoints, destination, config_path=config, matched=True,
                      checkpoint_methods={variant: "fastcut" for variant in checkpoints})
    report = json.loads(report_path.read_text(encoding="utf-8"))
    scores = {name: result["test"]["macro_f1"] for name, result in report["results"].items()}
    report["test_macro_f1_differences"] = {
        "256_minus_128_weak": scores["fastcut_256_weak"] - scores["fastcut_128_weak"],
        "256_minus_128_strong": scores["fastcut_256_strong"] - scores["fastcut_128_strong"],
        "strong_minus_weak_128": scores["fastcut_128_strong"] - scores["fastcut_128_weak"],
        "strong_minus_weak_256": scores["fastcut_256_strong"] - scores["fastcut_256_weak"],
    }
    save_json(report_path, report)
    return report_path


def run_grid(output):
    root = output_path(output)
    root.mkdir(parents=True, exist_ok=False)
    manifest, configs = prepare_configs(root)
    benchmark_config = root / "benchmark.yaml"
    benchmark_config.write_bytes((SRC4 / "configs/benchmark.yaml").read_bytes())
    jobs = {
        name: {"status": "queued", "size": size, "strength": [minimum, maximum],
               "config": str(configs[name]), "config_sha256": sha256(configs[name])}
        for name, (size, minimum, maximum) in VARIANTS.items()
    }
    jobs["benchmark"] = {"status": "queued", "output": str(root / "benchmark")}
    status = {"started_utc": utc_now(), "epochs": 15, "batch_size": 8,
              "manifest_sha256": sha256(manifest), "jobs": jobs}
    status_path = root / "status.json"
    checkpoints = {}
    save_json(status_path, status)

    for name, config in configs.items():
        job = jobs[name]
        job.update(status="running", started_utc=utc_now())
        save_json(status_path, status)
        print(f"Starting {name}", flush=True)
        work = root / name
        try:
            command = [sys.executable, "-B", "-u", "-m", "src4", "train", "fastcut", "--config", str(config)]
            with (work / "train.log").open("wb") as stdout, (work / "train.stderr.log").open("wb") as stderr:
                subprocess.run(command, cwd=REPO, stdout=stdout, stderr=stderr, check=True)
            checkpoints[name] = completed_checkpoint(work, status["epochs"])
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            job.update(status="failed", finished_utc=utc_now(), error=str(error))
            jobs["benchmark"]["status"] = "skipped"
            save_json(status_path, status)
            raise
        job.update(status="complete", finished_utc=utc_now(), checkpoint=str(checkpoints[name]))
        save_json(status_path, status)

    job = jobs["benchmark"]
    job.update(status="running", started_utc=utc_now())
    save_json(status_path, status)
    print("Starting matched CE benchmark", flush=True)
    try:
        with (root / "benchmark.log").open("w", encoding="utf-8") as stdout, \
                (root / "benchmark.stderr.log").open("w", encoding="utf-8") as stderr:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                report = benchmark_grid(manifest, checkpoints, root / "benchmark", benchmark_config)
    except Exception as error:
        job.update(status="failed", finished_utc=utc_now(), error=str(error))
        save_json(status_path, status)
        raise
    job.update(status="complete", finished_utc=utc_now(), report=str(report))
    save_json(status_path, status)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run_grid(args.output), flush=True)


if __name__ == "__main__":
    main()
