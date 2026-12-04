"""Measure the effect of translation on Kvasir-Capsule to AIIMS classification."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from benchamarks.shared.experiment import write_json
from benchamarks.shared.manifest import read_manifest
from benchamarks.shared.models import build_model, model_spec
from benchamarks.shared.training import set_seed

from .benchmark import _fit_groups
from .capsule_external_data import ALL_LABELS, CLASSES, TEST_CLASSES, aiims_test, describe, grouped_train_validation, kvasir_pool
from .capsule_pilot import translate_rows
from .fastcut_grid import VARIANTS, completed_checkpoint
from .inference import read_checkpoint
from .paths import SRC4, output_path, sha256


DEFAULT_CONFIG = SRC4 / "configs/capsule_external.yaml"
DEFAULT_MANIFEST = SRC4 / "data/splits_exploratory.csv"
METRICS = ("macro_f1", "mcc", "balanced_accuracy", "accuracy")
FIRST_FASTCUT = "fastcut_first"


class Frames(Dataset):
    def __init__(self, rows, size, *, augment):
        operations = [transforms.Resize((size, size))]
        if augment:
            operations.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ])
        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
        self.transform = transforms.Compose(operations)
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["image"]) as image:
            rgb = self.transform(image.convert("RGB"))
        return rgb, ALL_LABELS.index(row["anatomy"])


def frame_loader(rows, config, device, *, seed, augment=False, persistent=False):
    settings = config["training"]
    workers = settings["num_workers"]
    return DataLoader(
        Frames(rows, config["image_size"], augment=augment),
        batch_size=settings["batch_size"], shuffle=augment, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=persistent and workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def focal_loss(logits, targets):
    log_probability = F.log_softmax(logits.float(), dim=1)
    log_pt = log_probability.gather(1, targets[:, None]).squeeze(1)
    return (-((1 - log_pt.exp()).square()) * log_pt).mean()


def classification_scores(truth, predicted, classes):
    labels = [CLASSES.index(label) for label in classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, average=None, zero_division=0,
    )
    outside = len(CLASSES)
    display_predictions = np.where(np.isin(predicted, labels), predicted, outside)
    matrix = confusion_matrix(truth, display_predictions, labels=[*labels, outside])
    return {
        "mcc": float(matthews_corrcoef(truth, display_predictions)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "accuracy": float(accuracy_score(truth, predicted)),
        "per_class": {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(classes, precision, recall, f1, support)
        },
        "confusion_matrix": matrix[:-1].tolist(),
        "class_order": list(classes),
        "prediction_order": [*classes, "other_kvasir"],
    }


@torch.inference_mode()
def predict(model, loader, device, use_amp):
    model.eval()
    scores, truth, predicted = [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(images)
        probability = logits.float().softmax(dim=1)
        scores.append(probability.cpu())
        truth.append(targets)
        predicted.append(logits.argmax(dim=1).cpu())
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite classifier predictions")
    return torch.cat(truth).numpy(), torch.cat(predicted).numpy(), scores


def fit_classifier(train, validation, config, spec, seed, device, use_amp, work):
    work.mkdir(parents=True)
    set_seed(seed)
    model = build_model(spec, len(CLASSES)).to(device)
    settings = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    train_loader = frame_loader(train, config, device, seed=seed, augment=True, persistent=True)
    val_loader = frame_loader(validation, config, device, seed=seed, persistent=True)
    present = {row["anatomy"] for row in validation}
    shared_classes = tuple(label for label in TEST_CLASSES if label in present)
    use_selection = bool(shared_classes)
    val_classes = shared_classes or tuple(label for label in CLASSES if label in present)
    val_ids = [CLASSES.index(label) for label in val_classes]
    if use_selection:
        print(f"{work.parent.name}/{work.name}: early stopping after {settings['patience']} epochs "
              f"without macro-F1 improvement on {', '.join(val_classes)}", flush=True)
    best_f1 = -float("inf")
    best_epoch = 0
    history = []
    checkpoint = work / "best.pt"
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
            loss = focal_loss(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(labels)
        train_loss = total_loss.item() / len(train)
        if not np.isfinite(train_loss):
            raise FloatingPointError("Non-finite training loss")
        truth, predicted, _ = predict(model, val_loader, device, use_amp)
        scored = np.isin(truth, val_ids)
        metrics = classification_scores(truth[scored], predicted[scored], val_classes)
        history.append({"epoch": epoch, "loss": train_loss, "validation": metrics})
        print(f"{work.parent.name}/{work.name}: epoch {epoch}, val macro-F1 {metrics['macro_f1']:.4f}", flush=True)
        if (use_selection and metrics["macro_f1"] > best_f1) or (not use_selection and epoch == settings["epochs"]):
            best_f1, best_epoch = metrics["macro_f1"], epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "epoch": epoch, "seed": seed,
                        "classes": CLASSES, "model_spec": spec, "image_size": config["image_size"]}, temporary)
            temporary.replace(checkpoint)
        write_json(work / "validation.json", history)
        schedule.step()
        if use_selection and epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    return model, {"selected_epoch": best_epoch, "selection": "macro_f1" if use_selection else "fixed_epochs",
                   "selection_classes": list(shared_classes), "epochs_run": len(history),
                   "validation": history[best_epoch - 1]["validation"]}


def assess(model, rows, config, seed, device, use_amp, path):
    loader = frame_loader(rows, config, device, seed=seed)
    truth, predicted, probabilities = predict(model, loader, device, use_amp)
    records = [
        {"sample_id": row["sample_id"], "truth": ALL_LABELS[actual], "predicted": CLASSES[guess],
         "probabilities": scores}
        for row, actual, guess, scores in zip(rows, truth, predicted, probabilities.tolist(), strict=True)
    ]
    write_json(path, records)
    diagnostic = truth == ALL_LABELS.index("worms")
    return {
        **classification_scores(truth[~diagnostic], predicted[~diagnostic], TEST_CLASSES),
        "worms_diagnostic": {
            "frames": int(diagnostic.sum()),
            "predicted_counts": dict(Counter(CLASSES[index] for index in predicted[diagnostic])),
        },
    }


def deltas(scores, reference):
    return {metric: scores[metric] - reference[metric] for metric in METRICS}


def aggregate(seeds, variants):
    def summary(scores):
        return {metric: {"mean": mean(x[metric] for x in scores),
                         "sd": stdev(x[metric] for x in scores) if len(scores) > 1 else None}
                for metric in METRICS}

    native = [seed["native"]["test_original"] for seed in seeds.values()]
    result = {"native": summary(native)}
    for variant in variants:
        entries = [seed[variant] for seed in seeds.values()]
        result[variant] = {
            key: summary([entry[key] for entry in entries])
            for key in ("test_original", "test_translated", "native_on_translated",
                        "delta_full_pipeline", "delta_train_only", "delta_inference_only")
        }
    return result


def fastcut_checkpoints(grid, rows, digest, *, first_fastcut=None, grid_variants=None):
    checkpoints = {} if first_fastcut is None else {FIRST_FASTCUT: first_fastcut}
    selected = VARIANTS if grid_variants is None else dict.fromkeys(grid_variants)
    if grid is not None:
        checkpoints.update({name: completed_checkpoint(grid / name, 15) for name in selected})
    details = {}
    for variant, checkpoint in checkpoints.items():
        path = checkpoint.resolve()
        state = read_checkpoint(path)
        data = state["config"]["data"]
        degradation = data["degradation"]
        signature = (data["image_size"], degradation["min_strength"], degradation["max_strength"])
        if state["config"]["method"] != "fastcut" or (variant in VARIANTS and signature != VARIANTS[variant]):
            raise ValueError(f"Checkpoint settings do not match FastCUT variant {variant}: {path}")
        _fit_groups(state["fit_groups"], state["manifest_sha256"], rows, digest)
        size, low, high = signature
        details[variant] = {
            "path": str(path), "sha256": sha256(path), "epoch": state["epoch"],
            "size": size, "strength": [low, high], "resize_mode": data.get("resize_mode", "letterbox"),
            "degradation": degradation, "sampling_steps": state["config"]["sampling"]["steps"],
        }
    return details


def named_checkpoints(translators, reserved_names):
    details = {}
    for name, value in translators:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in reserved_names or name in details:
            raise ValueError(f"Invalid or duplicate translator name: {name}")
        path = Path(value).resolve()
        state = read_checkpoint(path)
        config = state["config"]
        data = config["data"]
        fitted_manifest = Path(data["manifest"])
        _fit_groups(state["fit_groups"], state["manifest_sha256"],
                    read_manifest(fitted_manifest), sha256(fitted_manifest))
        details[name] = {
            "path": str(path), "sha256": sha256(path), "epoch": state["epoch"],
            "method": config["method"], "size": data["image_size"],
            "sampling_steps": config["sampling"]["steps"],
            "img2img_strength": config["model"].get("img2img_strength"),
        }
    return details


def apply_unet_sampling(restorers, overrides):
    seen = set()
    for name, strength, steps in overrides:
        if name in seen or name not in restorers or restorers[name].get("method") != "unet":
            raise ValueError(f"Expected a distinct named U-Net translator for sampling override: {name}")
        strength, steps = float(strength), int(steps)
        if not 0 < strength <= 1 or steps < 1:
            raise ValueError(f"Invalid DDIM settings for {name}")
        restorers[name].update(img2img_strength=strength, sampling_steps=steps, sampling_override=True)
        seen.add(name)


def reuse_scores(source, report, splits, restorers, device, precision):
    previous = json.loads((source / "results.json").read_text(encoding="utf-8"))
    for key in ("protocol", "checkpoint_selection", "config", "inputs", "classes", "test_classes"):
        if previous.get(key) != report[key]:
            raise ValueError(f"Cannot reuse previous results with different {key}")
    if previous["device"] != str(device) or previous["classifier_precision"] != precision:
        raise ValueError("Cannot reuse results from a different device or precision")
    if json.loads((source / "splits.json").read_text(encoding="utf-8")) != splits:
        raise ValueError("Cannot reuse previous results with different split rows")

    reused = {}
    for seed in report["config"]["seeds"]:
        prior_seed = previous["by_seed"][str(seed)]
        baseline = source / f"seed_{seed}" / "native"
        if "native" not in prior_seed or not (baseline / "best.pt").is_file():
            raise ValueError(f"No completed native baseline for seed {seed} in {source}")
        selected = {"native": prior_seed["native"]}
        for name, info in restorers.items():
            if name not in prior_seed:
                continue
            before = previous["restorers"][name]
            if any(before.get(key) != info.get(key)
                   for key in ("sha256", "sampling_steps", "img2img_strength")):
                raise ValueError(f"Cannot reuse {name} with different translator weights or sampling")
            selected[name] = prior_seed[name]
        reused[str(seed)] = selected
    return reused


def run_comparison(train, validation, test, config, restorers, output, report, *, reuse_from=None):
    device = torch.device(config["device"] if config["device"] != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = config["training"]["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    precision = "bf16" if use_amp else "float32"
    report.update(device=str(device), classifier_precision=precision, by_seed={})
    spec = model_spec({"task": "anatomy", "model": config["model"]})
    report_path = output / "results.json"
    write_json(report_path, report)
    previous_hub = torch.hub.get_dir()
    torch.hub.set_dir(str(SRC4 / "outputs" / "torch_hub"))
    source_rows = train + validation + test
    source_targets = [(row["sample_id"], row["anatomy"]) for row in source_rows]
    baseline_root = output if reuse_from is None else reuse_from
    try:
        if reuse_from is not None:
            splits = {"train": train, "validation": validation, "test": test}
            reused = reuse_scores(reuse_from, report, splits, restorers, device, precision)
            report.update(by_seed=reused, reused_from=str(reuse_from),
                          reused_variants={seed: list(scores) for seed, scores in reused.items()})
            write_json(report_path, report)
            print(f"Reusing completed results from {reuse_from}", flush=True)
        for seed in config["seeds"]:
            if str(seed) in report["by_seed"]:
                continue
            seed_report = report["by_seed"][str(seed)] = {}
            work = output / f"seed_{seed}" / "native"
            model, scores = fit_classifier(train, validation, config, spec, seed, device, use_amp, work)
            scores["test_original"] = assess(model, test, config, seed, device, use_amp, work / "test_original.json")
            seed_report["native"] = scores
            del model
            write_json(report_path, report)

        for variant, info in restorers.items():
            pending = [seed for seed in config["seeds"] if variant not in report["by_seed"][str(seed)]]
            if not pending:
                continue
            print(f"Translating shared frames with {variant}", flush=True)
            with TemporaryDirectory(prefix=f"{variant}_", dir=output) as temporary:
                sampling = {}
                if info.get("sampling_override"):
                    sampling = {"steps": info["sampling_steps"], "img2img_strength": info["img2img_strength"]}
                generated = translate_rows(
                    source_rows, Path(info["path"]), device, Path(temporary) / "frames",
                    config["translation_batch_size"], **sampling,
                )
                if [(row["sample_id"], row["anatomy"]) for row in generated] != source_targets:
                    raise ValueError(f"Translator returned misaligned frames for {variant}")
                translated_train = generated[:len(train)]
                translated_val = generated[len(train):len(train) + len(validation)]
                translated_test = generated[len(train) + len(validation):]
                for seed in pending:
                    seed_report = report["by_seed"][str(seed)]
                    work = output / f"seed_{seed}" / variant
                    model, scores = fit_classifier(translated_train, translated_val, config, spec, seed, device,
                                                   use_amp, work)
                    scores["test_translated"] = assess(model, translated_test, config, seed, device, use_amp,
                                                       work / "test_translated.json")
                    scores["test_original"] = assess(model, test, config, seed, device, use_amp,
                                                     work / "test_original.json")
                    native = build_model(spec, len(CLASSES), initialize=False).to(device)
                    baseline = baseline_root / f"seed_{seed}" / "native" / "best.pt"
                    native.load_state_dict(torch.load(baseline, map_location="cpu", weights_only=True)["model"])
                    scores["native_on_translated"] = assess(native, translated_test, config, seed, device, use_amp,
                                                            work / "native_on_translated.json")
                    base = seed_report["native"]["test_original"]
                    for key, view in (("full_pipeline", "test_translated"), ("train_only", "test_original"),
                                      ("inference_only", "native_on_translated")):
                        scores[f"delta_{key}"] = deltas(scores[view], base)
                    seed_report[variant] = scores
                    del model, native
                    write_json(report_path, report)
    except Exception as error:
        report.update(status="failed", error=str(error))
        write_json(report_path, report)
        raise
    finally:
        torch.hub.set_dir(previous_hub)
    report.update(status="complete", summary=aggregate(report["by_seed"], restorers))
    write_json(report_path, report)
    return report_path


def validate_config(config):
    training = config["training"]
    if min(training["epochs"], training["patience"], training["batch_size"], config["translation_batch_size"]) < 1:
        raise ValueError("Epochs, patience and batch sizes must be positive")
    if training["num_workers"] < 0 or config["image_size"] < 32:
        raise ValueError("Expected nonnegative workers and image_size of at least 32")
    seeds = config["seeds"]
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct, nonnegative integer seeds")


def run(manifest, aiims, grid, output, config, *, prepare_only=False, first_fastcut=None,
        grid_variants=None, reuse_from=None, translators=(), unet_sampling=()):
    validate_config(config)
    output = output_path(output)
    manifest_digest = sha256(manifest)
    rows = read_manifest(manifest)
    pool, ambiguous = kvasir_pool(rows)
    train, validation = grouped_train_validation(pool, config["split_seed"])
    test = aiims_test(aiims.resolve())
    restorers = {} if prepare_only else fastcut_checkpoints(
        grid, rows, manifest_digest, first_fastcut=first_fastcut, grid_variants=grid_variants,
    )
    if not prepare_only:
        restorers.update(named_checkpoints(translators, {"native", *restorers}))
        apply_unet_sampling(restorers, unet_sampling)
        if not restorers:
            raise ValueError("Provide at least one translator checkpoint")
    test_scored = [row for row in test if row["split"] == "test"]
    diagnostic = [row for row in test if row["split"] == "diagnostic"]
    report = {
        "status": "prepared" if prepare_only else "running",
        "protocol": "kvasir14_aiims9", "checkpoint_selection": "macro_f1_on_shared_validation_classes",
        "config": config, "restorers": restorers,
        "inputs": {"manifest": str(manifest.resolve()), "manifest_sha256": manifest_digest,
                   "aiims": str(aiims.resolve())},
        "classes": list(CLASSES), "test_classes": list(TEST_CLASSES),
        "probability_class_order": list(CLASSES), "excluded_ambiguous_kvasir_frames": ambiguous,
        "splits": {"train": describe(train), "validation": describe(validation), "test": describe(test_scored),
                   "worms_diagnostic": describe(diagnostic)},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "splits.json", {"train": train, "validation": validation, "test": test})
    if prepare_only:
        report_path = output / "results.json"
        write_json(report_path, report)
        return report_path
    return run_comparison(train, validation, test, config, restorers, output, report,
                          reuse_from=reuse_from.resolve() if reuse_from is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--aiims", type=Path, required=True, help="Extracted CV2024 test with class folders")
    parser.add_argument("--fastcut-grid", type=Path, help="Directory containing the four completed FastCUT variants")
    parser.add_argument("--fastcut-variant", action="append", choices=VARIANTS, help="Select a grid variant; repeat to select more")
    parser.add_argument("--first-fastcut", type=Path, help="Optional first FastCUT checkpoint for comparison")
    parser.add_argument("--translator", nargs=2, action="append", default=[], metavar=("NAME", "CHECKPOINT"),
                        help="Named SRC4 CE-to-ENDO checkpoint. Repeat to compare multiple models.")
    parser.add_argument("--unet-sampling", nargs=3, action="append", default=[], metavar=("NAME", "STRENGTH", "STEPS"),
                        help="Override img2img strength and DDIM steps for a named U-Net checkpoint")
    parser.add_argument("--reuse-from", type=Path, help="Reuse completed scores and native checkpoint from a matching run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--prepare-only", action="store_true", help="Validate data and save the split without training")
    args = parser.parse_args()
    if args.fastcut_variant and args.fastcut_grid is None:
        parser.error("--fastcut-variant requires --fastcut-grid")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seeds is not None:
        config["seeds"] = args.seeds
    torch.set_num_threads(4)
    print(run(args.manifest, args.aiims, args.fastcut_grid, args.output,
              config, prepare_only=args.prepare_only, first_fastcut=args.first_fastcut,
              grid_variants=args.fastcut_variant, reuse_from=args.reuse_from,
              translators=args.translator, unet_sampling=args.unet_sampling), flush=True)


if __name__ == "__main__":
    main()
