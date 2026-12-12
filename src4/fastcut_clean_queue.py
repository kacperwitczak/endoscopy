"""Run unpaired FastCUT with Telea and compare full AIIMS against an AIIMS-free control."""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from .paths import REPO, SRC4, output_path, sha256


FULL_AIIMS_HYPERKVASIR = "fastcut_full_hyperkvasir_telea_full_aiims"
NO_AIIMS_HYPERKVASIR = "fastcut_full_hyperkvasir_telea_no_aiims"
FULL_AIIMS_VARIANTS = (
    FULL_AIIMS_HYPERKVASIR, "fastcut_curated_hyperkvasir_telea_full_aiims", "fastcut_capsule_telea_full_aiims",
)
VARIANTS = (*FULL_AIIMS_VARIANTS, NO_AIIMS_HYPERKVASIR)
FULL_SOURCE = "source_frames_full_aiims.csv"
CONTROL_SOURCE = "source_frames_no_aiims.csv"
CAPSULE_SOURCES = {"KVASIR", "SEE-AI", "KID", "AIIMS"}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RECORDING = re.compile(r"([0-9a-f]{16})_\d+", re.I)


def image_files(root):
    return sorted(path for path in root.rglob("*")
                  if path.suffix.casefold() in SUFFIXES and path.is_file())


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare_inputs(args, output):
    from .capsule_external_data import aiims_test, grouped_train_validation, kvasir_pool

    official_aiims = [
        dict(path=row["image"], partition="aiims_official_test", source="AIIMS", sha256=sha256(row["image"]))
        for row in aiims_test(args.aiims)
    ]
    held_out = {row["sha256"] for row in official_aiims}
    seen = set(held_out)
    source, excluded = [], Counter()
    aiims_hashes = set(held_out)
    for partition in ("training", "validation"):
        for path in image_files(args.cv2024 / partition):
            dataset = path.parent.name
            if dataset not in CAPSULE_SOURCES:
                excluded[dataset] += 1
                continue
            digest = sha256(path)
            if dataset == "AIIMS":
                aiims_hashes.add(digest)
            if digest in seen:
                excluded["aiims_test_duplicate" if digest in held_out else "duplicate"] += 1
                continue
            seen.add(digest)
            source.append(dict(path=str(path), partition=partition, source=dataset, sha256=digest))
    sources = Counter(row["source"] for row in source)
    if set(sources) != CAPSULE_SOURCES:
        raise ValueError(f"Expected all four Capsule Vision development sources, found {dict(sources)}")
    without_aiims = [row for row in source if row["sha256"] not in aiims_hashes]

    kvasir = []
    for path in image_files(args.kvasir):
        relative = path.relative_to(args.kvasir)
        match = RECORDING.fullmatch(path.stem)
        if match is None or len(relative.parts) != 2:
            raise ValueError(f"Expected a Kvasir class folder and recording ID: {path}")
        group = f"capsule/video/{match[1].lower()}"
        kvasir.append(dict(sample_id=f"capsule/{relative.as_posix()}", group_id=group, study_id=group,
                           dataset="kvasir_capsule", domain="capsule", image=str(path),
                           mask="", anatomy="", split="expert_train"))
    pool, _ = kvasir_pool(kvasir)
    _, validation = grouped_train_validation(pool, seed=42)
    held_out_recordings = {row["group_id"].rsplit("/", 1)[-1] for row in validation}
    target = [{"image": row["path"]} for row in source if row["source"] == "KVASIR"
              and (match := RECORDING.fullmatch(Path(row["path"]).stem))
              and match[1].lower() not in held_out_recordings]
    if not target:
        raise ValueError("No Kvasir-Capsule target frames remain")
    hyperkvasir = image_files(args.hyperkvasir)
    if not hyperkvasir or not any("pathological-findings" in path.parts for path in hyperkvasir):
        raise ValueError(f"Expected the HyperKvasir labeled-images root: {args.hyperkvasir}")
    summary = {"capsule_source_counts": dict(sources), "excluded_capsule_frames": dict(excluded),
               "capsule_target_frames": len(target), "kvasir_inventory_frames": len(kvasir),
               "hyperkvasir_inventory_frames": len(hyperkvasir), "aiims_test_frames": len(official_aiims),
               "full_aiims": {
                   "variants": list(FULL_AIIMS_VARIANTS), "development_aiims_frames": sources["AIIMS"],
                   "official_aiims_frames": len(official_aiims), "source_frames": len(source) + len(official_aiims),
               },
               "no_aiims": {"variant": NO_AIIMS_HYPERKVASIR, "aiims_frames": 0, "source_frames": len(without_aiims)}}
    if output is not None:
        write_csv(output / FULL_SOURCE, source + official_aiims)
        write_csv(output / CONTROL_SOURCE, without_aiims)
        write_csv(output / "capsule_target.csv", target)
        write_csv(output / "kvasir_inventory.csv", kvasir)
        summary["sha256"] = {name: sha256(output / name) for name in
                             (FULL_SOURCE, CONTROL_SOURCE, "capsule_target.csv", "kvasir_inventory.csv")}
    return summary


def translator_commands(args, python):
    output = args.output
    curated = output / "curation" / "curated.csv"
    telea_map = output / "telea" / "mapping.json"
    capsule_telea = output / "telea_capsule" / "mapping.json"
    yield "telea", python + ["src4.fastcut_telea", "--hyperkvasir", args.hyperkvasir,
                             "--output", telea_map.parent]
    yield "telea_capsule", python + ["src4.fastcut_telea", "--capsule-manifest", output / FULL_SOURCE,
                                     "--output", capsule_telea.parent]
    yield "curation", python + ["src4.select_fastcut_style", "--root", args.hyperkvasir,
                                "--output", curated.parent, "--telea-map", telea_map]
    targets = (
        (telea_map, []),
        (telea_map, ["--target-manifest", curated]),
        (capsule_telea, ["--target-manifest", output / "capsule_target.csv", "--capsule-target"]),
        (telea_map, []),
    )
    for variant, (target_map, target) in zip(VARIANTS, targets, strict=True):
        manifest_name = CONTROL_SOURCE if variant == NO_AIIMS_HYPERKVASIR else FULL_SOURCE
        yield variant, python + [
            "src4.fastcut_multisource", "train", "--output", output / variant,
            "--source-manifest", output / manifest_name, "--cv2024", args.cv2024,
            "--source-telea-map", capsule_telea, "--target-telea-map", target_map,
            "--hyperkvasir", args.hyperkvasir, "--epochs", args.epochs, "--batch", args.batch, *target,
        ]


def commands(args, checkpoints):
    python = [sys.executable, "-B", "-u", "-m"]
    output = args.output
    profile = output / "hyperkvasir_lab_profile.json"
    if args.reuse_fastcut_from is None:
        yield from translator_commands(args, python)
    yield "lab_profile", [sys.executable, "-B", "-u", "-c",
                          "from pathlib import Path; import sys; from src4.lab_color import fit; fit(*map(Path, sys.argv[1:]))",
                          args.hyperkvasir, profile]
    for task in ("binary", "multiclass"):
        common = python + [
            "src4.capsule_external", "--manifest", output / "kvasir_inventory.csv", "--cv2024", args.cv2024,
            "--aiims", args.aiims, "--config", output / "benchmark.yaml", "--shared-classes-only",
            "--cap-normal-evaluation",
            "--seeds", *args.seeds, "--lab-color", profile, "--translation-cache", output / "translation_cache",
        ]
        if task == "binary":
            common.append("--binary")
        for variant in VARIANTS:
            common.extend(("--legacy-fastcut", variant, checkpoints(variant)))
        mixed = output / f"{task}_mix25"
        yield mixed.name, common + ["--output", mixed, "--mix-translated-probability", .25, "--mixed-translated-test"]
        full = output / f"{task}_translated100"
        yield full.name, common + ["--output", full, "--reuse-from", mixed, "--reuse-native-only"]


def last_checkpoint(output, variant, epochs):
    candidates = list((output / variant / "runs").glob(f"*/checkpoints/epoch_{epochs:04d}.pt"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one epoch-{epochs} checkpoint for {variant}, found {len(candidates)}")
    return candidates[0]


def summarize(output):
    rows, aiims_rows = [], []
    for task in ("binary", "multiclass"):
        for protocol in ("mix25", "translated100"):
            result = json.loads((output / f"{task}_{protocol}" / "results.json").read_text(encoding="utf-8"))
            seeds = list(result["by_seed"].values())
            for test_view in ("original", "translated"):
                field = f"test_{test_view}"
                metrics = ("macro_f1", "mcc", "average_precision" if task == "binary" else "macro_average_precision")
                for metric in metrics:
                    full = [seed[FULL_AIIMS_HYPERKVASIR][field][metric] for seed in seeds]
                    control = [seed[NO_AIIMS_HYPERKVASIR][field][metric] for seed in seeds]
                    changes = [left - right for left, right in zip(full, control, strict=True)]
                    aiims_rows.append(dict(task=task, training_protocol=protocol, test_view=test_view,
                                           metric=metric, seeds=len(changes), full_aiims_mean=mean(full),
                                           no_aiims_mean=mean(control), mean_delta=mean(changes),
                                           sd_delta=stdev(changes) if len(changes) > 1 else ""))
            checks = [("native", "native", "test_original", "original")] if protocol == "mix25" else []
            for name in (*VARIANTS, "lab_color"):
                checks.extend(((name, name, "test_original", "original"),
                               (name, name, "test_translated", "translated")))
                if protocol == "mix25":
                    checks.append(("native", name, "native_on_translated", "translated"))
            for trained, name, key, test_view in checks:
                scores = [seed[name][key] for seed in seeds]
                metrics = ("macro_f1", "mcc", "balanced_accuracy", "average_precision",
                           "macro_average_precision", "roc_auc", "macro_roc_auc", "sensitivity", "specificity")
                for metric in metrics:
                    if metric not in scores[0]:
                        continue
                    values = [score[metric] for score in scores]
                    rows.append(dict(task=task, training_protocol="native" if trained == "native" else protocol,
                                     classifier_training=trained, test_view=test_view,
                                     test_translator=name if test_view == "translated" else "",
                                     translator_fit_included_aiims_test=name in FULL_AIIMS_VARIANTS,
                                     metric=metric, seeds=len(values), mean=mean(values),
                                     sd=stdev(values) if len(values) > 1 else ""))
    write_csv(output / "comparison.csv", rows)
    write_csv(output / "aiims_comparison.csv", aiims_rows)


def run(args):
    import torch
    import torchvision
    import yaml

    from .capsule_external import DEFAULT_CONFIG, write_json

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. Check the driver and the installed PyTorch build.")
    previous = args.reuse_fastcut_from
    reused_checkpoints = {}
    if previous is not None:
        reused_checkpoints = {name: last_checkpoint(previous, name, args.epochs) for name in VARIANTS}
        inventory = previous / "kvasir_inventory.csv"
        inventory_bytes = inventory.read_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    logs = args.output / "logs"
    logs.mkdir()
    if previous is None:
        inputs = prepare_inputs(args, args.output)
    else:
        (args.output / "kvasir_inventory.csv").write_bytes(inventory_bytes)
        inputs = {"reused_fastcut_run": str(previous), "reused_fastcut_checkpoints": {
            name: {"path": str(path), "sha256": sha256(path)} for name, path in reused_checkpoints.items()
        }, "kvasir_inventory_sha256": sha256(inventory)}
    write_json(args.output / "inputs.json", inputs)
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["image_size"] = 128
    config["training"].update(color_jitter=False, batch_size=args.classifier_batch,
                              shared_classes_batch_size=args.classifier_batch)
    (args.output / "benchmark.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(args.output / "environment.json", {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "src4_dirty": bool(subprocess.check_output(
            ["git", "status", "--short", "--", "src4"], cwd=REPO, text=True).strip()),
        "python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    })
    status_path = args.output / "queue.json"
    def checkpoint(name):
        if previous is not None:
            return reused_checkpoints[name]
        return last_checkpoint(args.output, name, args.epochs)

    status = {name: {"state": "queued"} for name, _ in commands(args, lambda name: name)}
    status["comparison"] = {"state": "queued"}
    write_json(status_path, status)
    for name, argv in commands(args, checkpoint):
        command = list(map(str, argv))
        log_path = logs / f"{name}.log"
        status[name].update(state="running", log=str(log_path), command=command)
        write_json(status_path, status)
        print(f"Starting {name} | {log_path}", flush=True)
        with log_path.open("x", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=False)
        status[name].update(state="complete" if result.returncode == 0 else "failed", exit_code=result.returncode)
        write_json(status_path, status)
        if result.returncode:
            raise SystemExit(f"{name} failed with code {result.returncode}. See {log_path}")
    summarize(args.output)
    status["comparison"].update(state="complete", path=str(args.output / "comparison.csv"),
                                aiims_path=str(args.output / "aiims_comparison.csv"))
    write_json(status_path, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv2024", type=Path, default=SRC4 / "data/capsule_vision_2024/Dataset")
    parser.add_argument("--aiims", type=Path, default=SRC4 / "data/aiims_cv2024")
    parser.add_argument("--kvasir", type=Path, default=REPO / "datasets/kvasir-capsule-labeled-images/labelled_images")
    parser.add_argument("--hyperkvasir", type=Path,
                        default=REPO / "datasets/hyper-kvasir-labeled-images (1)/labeled-images")
    parser.add_argument("--output", type=Path, default=SRC4 / "outputs/fastcut_clean")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--classifier-batch", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="Print all stages without reading data or training")
    action.add_argument("--check-data", action="store_true", help="Check all local datasets without training")
    action.add_argument("--run", action="store_true", help="Start the queue in a fresh output directory")
    parser.add_argument("--reuse-fastcut-from", type=Path, help="Reuse FastCUT weights from an earlier queue and train fresh classifiers")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.classifier_batch) < 1:
        parser.error("Epochs and batch sizes must be positive")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct and nonnegative")
    args.output = output_path(args.output)
    if args.reuse_fastcut_from is not None:
        args.reuse_fastcut_from = args.reuse_fastcut_from.resolve()
    for name in ("cv2024", "aiims", "kvasir", "hyperkvasir"):
        setattr(args, name, getattr(args, name).resolve())
    if args.dry_run:
        plan = dict((name, list(map(str, command))) for name, command in commands(
            args, lambda name: last_checkpoint(args.reuse_fastcut_from, name, args.epochs)
            if args.reuse_fastcut_from is not None else f"<{name}:epoch_{args.epochs:04d}.pt>"))
        print(json.dumps({"prepare": "Reuse translator checkpoints and inventory" if args.reuse_fastcut_from is not None
                          else "Dataset validation and manifests", **plan,
                          "comparison": [str(args.output / file) for file in ("comparison.csv", "aiims_comparison.csv")]},
                         indent=2))
    elif args.check_data:
        print(json.dumps(prepare_inputs(args, None), indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
