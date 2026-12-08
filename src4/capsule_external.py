"""Measure the effect of translation on Kvasir-Capsule to AIIMS classification."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from time import sleep

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, matthews_corrcoef,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from torchvision import transforms

from benchamarks.shared.experiment import write_json as write_json_once
from benchamarks.shared.manifest import read_manifest
from benchamarks.shared.training import set_seed

from .benchmark import _fit_groups
from .capsule_classifier import GastroNetClassifier, build_model, checkpoint_module, model_spec
from .capsule_cv2024_data import cv2024_development
from .capsule_external_data import CLASSES, TEST_CLASSES, aiims_test, describe, grouped_train_validation, kvasir_pool
from .capsule_pilot import SEED as TRANSLATION_SEED, translate_rows
from .capsule_translation_cache import cached_rows, entry_path, input_digest, translated_rows
from .fastcut_grid import VARIANTS, completed_checkpoint
from .inference import read_checkpoint, read_legacy_control, read_legacy_cut
from .data import seed_for
from .paths import SRC4, output_path, sha256


DEFAULT_CONFIG = SRC4 / "configs/capsule_external.yaml"
DEFAULT_MANIFEST = SRC4 / "data/splits_exploratory.csv"
DEFAULT_TRANSLATION_CACHE = SRC4 / "outputs/translation_cache"
METRICS = ("macro_f1", "mcc", "balanced_accuracy", "accuracy")
BINARY_CLASSES = ("normal", "pathology")
BINARY_METRICS = ("sensitivity", "specificity", "average_precision", "roc_auc",
                  "precision_pathology", "f1_pathology", "npv", "false_positive_rate", "brier_score")
PROBABILITY_METRICS = ("macro_average_precision", "macro_roc_auc", "log_loss")
FIRST_FASTCUT = "fastcut_first"


def write_json(path, value):
    # Windows readers can briefly block replacement of a live report or history file.
    for attempt in range(6):
        try:
            write_json_once(path, value)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 5:
                raise
            sleep(0.1 * (attempt + 1))


class Frames(Dataset):
    def __init__(self, rows, size, labels, *, augment, color_jitter=True,
                 translated_images=(), mix_probability=0.0, paired_views=False):
        operations = [transforms.Resize((size, size))]
        if augment:
            operations.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
            ])
            if color_jitter:
                operations.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
        self.transform = transforms.Compose(operations)
        self.rows = rows
        self.labels = labels
        self.translated_images = translated_images
        self.mix_probability = mix_probability
        self.paired_views = paired_views
        self.view_generator = None

    def __len__(self):
        return len(self.rows)

    def load_image(self, path):
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))

    def __getitem__(self, index):
        row = self.rows[index]
        path = row["image"]
        label = self.labels.index(row["anatomy"])
        if getattr(self, "paired_views", False):
            return torch.stack((self.load_image(path), self.load_image(self.translated_images[index]))), label
        if self.translated_images:
            if self.view_generator is None:
                self.view_generator = torch.Generator().manual_seed(seed_for(torch.initial_seed(), "training-view"))
            if torch.rand((), generator=self.view_generator).item() < self.mix_probability:
                path = self.translated_images[index]
        return self.load_image(path), label


def balanced_recording_sampler(rows, seed):
    pairs = [(row["anatomy"], row["group_id"]) for row in rows]
    frames_per_pair = Counter(pairs)
    recordings_per_class = Counter(label for label, _ in frames_per_pair)
    weights = [
        1 / (recordings_per_class[label] * frames_per_pair[label, recording])
        for label, recording in pairs
    ]
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def frame_loader(rows, config, device, labels, *, seed, augment=False, persistent=False,
                 translated_images=(), mix_probability=0.0, paired_views=False):
    settings = config["training"]
    workers = settings["num_workers"]
    sampler = None
    if augment and settings.get("sampling") == "balanced_recordings":
        sampler = balanced_recording_sampler(rows, seed)
    return DataLoader(
        Frames(rows, config["image_size"], labels, augment=augment, color_jitter=settings.get("color_jitter", True),
               translated_images=translated_images, mix_probability=mix_probability, paired_views=paired_views),
        batch_size=settings["batch_size"], shuffle=augment and sampler is None, sampler=sampler, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=persistent and workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def focal_loss(logits, targets):
    log_probability = F.log_softmax(logits.float(), dim=1)
    log_pt = log_probability.gather(1, targets[:, None]).squeeze(1)
    return (-((1 - log_pt.exp()).square()) * log_pt).mean()


def classification_scores(truth, predicted, classes, *, class_order=CLASSES, probabilities=None):
    labels = [class_order.index(label) for label in classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, average=None, zero_division=0,
    )
    outside = len(class_order)
    display_predictions = np.where(np.isin(predicted, labels), predicted, outside)
    binary = tuple(classes) == BINARY_CLASSES
    prediction_labels = labels if binary else [*labels, outside]
    matrix = confusion_matrix(truth, display_predictions, labels=prediction_labels)
    scores = {
        "mcc": float(matthews_corrcoef(truth, display_predictions)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "accuracy": float(accuracy_score(truth, predicted)),
        "per_class": {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(classes, precision, recall, f1, support)
        },
        "confusion_matrix": matrix[:len(labels)].tolist(),
        "class_order": list(classes),
        "prediction_order": list(classes) if binary else [*classes, "other_kvasir"],
    }
    if binary:
        tn, fp, fn, tp = (int(value) for value in matrix.ravel())
        scores.update(sensitivity=float(recall[1]), specificity=float(recall[0]),
                      precision_pathology=float(precision[1]), f1_pathology=float(f1[1]),
                      npv=tn / (tn + fn) if tn + fn else 0.0, false_positive_rate=1.0 - float(recall[0]),
                      tn=tn, fp=fp, fn=fn, tp=tp)
    if probabilities is not None:
        truth_array = np.asarray(truth)
        true_probabilities = probabilities[np.arange(len(truth_array)), truth_array]
        scores["log_loss"] = float(-np.log(np.clip(true_probabilities, 1e-12, 1)).mean())
        for label, index in zip(classes, labels, strict=True):
            positive = truth_array == index
            if positive.any() and not positive.all():
                probability = probabilities[:, index]
                scores["per_class"][label].update(
                    average_precision=float(average_precision_score(positive, probability)),
                    roc_auc=float(roc_auc_score(positive, probability)),
                )
        for metric in ("average_precision", "roc_auc"):
            values = [entry[metric] for entry in scores["per_class"].values() if metric in entry]
            if values:
                scores[f"macro_{metric}"] = mean(values)
        if binary:
            pathology = scores["per_class"]["pathology"]
            scores.update({key: pathology[key] for key in ("average_precision", "roc_auc") if key in pathology})
            positive = np.asarray(truth) == class_order.index("pathology")
            probability = probabilities[:, class_order.index("pathology")]
            scores["brier_score"] = float(np.mean((probability - positive) ** 2))
    return scores


def binary_monitor(config, classes):
    return config["training"].get("binary_monitor", "macro_f1") if tuple(classes) == BINARY_CLASSES else "macro_f1"


def select_mcc_threshold(truth, probability):
    fpr, tpr, thresholds = roc_curve(truth, probability, drop_intermediate=False)
    prevalence = np.mean(truth)
    predicted_positive = prevalence * tpr + (1 - prevalence) * fpr
    denominator = np.sqrt(predicted_positive * (1 - predicted_positive))
    numerator = np.sqrt(prevalence * (1 - prevalence)) * (tpr - fpr)
    mcc = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    best = np.flatnonzero(np.isclose(mcc, mcc.max(), rtol=0, atol=1e-12))
    valid = best[np.isfinite(thresholds[best])]
    if not len(valid):
        return 0.5
    return float(thresholds[valid[np.argmin(np.abs(thresholds[valid] - 0.5))]])


@torch.inference_mode()
def predict(model, loader, device, use_amp):
    model.eval()
    scores, truth, predicted = [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        paired = images.ndim == 5
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(images.flatten(0, 1) if paired else images)
        probability = logits.float().softmax(dim=1)
        if paired:
            probability = probability.unflatten(0, (len(targets), images.shape[1])).mean(dim=1)
        scores.append(probability.cpu())
        truth.append(targets)
        predicted.append((probability if paired else logits).argmax(dim=1).cpu())
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite classifier predictions")
    return torch.cat(truth).numpy(), torch.cat(predicted).numpy(), scores


def fit_classifier(train, validation, config, spec, seed, device, use_amp, work, *, classes, test_classes,
                   translated_images=(), mix_probability=0.0, paired_views=False, translated_validation_images=()):
    work.mkdir(parents=True)
    set_seed(seed)
    model = build_model(spec, len(classes)).to(device)
    trained = checkpoint_module(model)
    settings = config["training"]
    optimizer = torch.optim.AdamW(trained.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    train_loader = frame_loader(train, config, device, classes, seed=seed, augment=True, persistent=True,
                                translated_images=translated_images, mix_probability=mix_probability,
                                paired_views=paired_views)
    val_loader = frame_loader(validation, config, device, classes, seed=seed,
                              persistent=trained is model or paired_views,
                              translated_images=translated_validation_images, paired_views=paired_views)
    if isinstance(model, GastroNetClassifier) and not paired_views:
        print(f"{work.parent.name}/{work.name}: caching frozen GastroNet validation embeddings", flush=True)
        write_json(work / "encoder.json", model.metadata)
        features, labels = [], []
        for images, targets in val_loader:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                features.append(model.embed(images.to(device, non_blocking=True)).cpu())
            labels.append(targets)
        val_loader = DataLoader(TensorDataset(torch.cat(features), torch.cat(labels)),
                                batch_size=settings["batch_size"])
    present = {row["anatomy"] for row in validation}
    shared_classes = tuple(label for label in test_classes if label in present)
    use_selection = bool(shared_classes)
    val_classes = shared_classes or tuple(label for label in classes if label in present)
    val_ids = [classes.index(label) for label in val_classes]
    monitor = binary_monitor(config, classes)
    min_delta = settings.get("min_delta", 0.0)
    if use_selection:
        print(f"{work.parent.name}/{work.name}: early stopping after {settings['patience']} epochs "
              f"without {monitor} improvement on {', '.join(val_classes)}", flush=True)
    best_score = patience_score = -float("inf")
    patience_epoch = 0
    selected_predictions = None
    best_epoch = 0
    history = []
    checkpoint = work / "best.pt"
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            source_count = len(labels)
            if paired_views:
                labels = labels.repeat_interleave(images.shape[1])
                images = images.flatten(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
            loss = focal_loss(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * source_count
            correct += (logits.detach().argmax(dim=1) == labels).sum()
        train_loss = total_loss.item() / len(train)
        if not np.isfinite(train_loss):
            raise FloatingPointError("Non-finite training loss")
        validation_model = model if paired_views else trained
        truth, predicted, probabilities = predict(validation_model, val_loader, device, use_amp)
        scored = np.isin(truth, val_ids)
        metrics = classification_scores(truth[scored], predicted[scored], val_classes, class_order=classes,
                                        probabilities=probabilities.numpy()[scored])
        train_accuracy = correct.item() / (len(train) * (2 if paired_views else 1))
        history.append({"epoch": epoch, "loss": train_loss, "train_accuracy": train_accuracy,
                        "validation": metrics})
        ap_log = f", val AP {metrics['average_precision']:.4f}" if "average_precision" in metrics else ""
        print(f"{work.parent.name}/{work.name}: epoch {epoch}, val macro-F1 {metrics['macro_f1']:.4f}"
              f"{ap_log}, val MCC {metrics['mcc']:.4f}", flush=True)
        score = metrics[monitor]
        if score > patience_score + min_delta:
            patience_score, patience_epoch = score, epoch
        if (use_selection and score > best_score) or (not use_selection and epoch == settings["epochs"]):
            best_score, best_epoch = score, epoch
            if monitor == "average_precision":
                selected_predictions = truth[scored], probabilities.numpy()[scored]
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"model": trained.state_dict(), "epoch": epoch, "seed": seed,
                        "classes": classes, "model_spec": spec, "image_size": config["image_size"]}, temporary)
            temporary.replace(checkpoint)
        write_json(work / "validation.json", history)
        schedule.step()
        if use_selection and epoch - patience_epoch >= settings["patience"]:
            break
    trained.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    selected = {"selected_epoch": best_epoch, "selection": monitor if use_selection else "fixed_epochs",
                "selection_classes": list(shared_classes), "epochs_run": len(history),
                "validation": history[best_epoch - 1]["validation"]}
    if selected_predictions is not None:
        truth, probabilities = selected_predictions
        threshold = select_mcc_threshold(truth, probabilities[:, 1])
        selected["decision_threshold"] = threshold
        write_json(work / "decision.json", {"threshold": threshold, "selection": "max_validation_mcc",
                                            "epoch": best_epoch, "positive_class": "pathology"})
        selected["validation_at_threshold"] = classification_scores(
            truth, (probabilities[:, 1] >= threshold).astype(int), val_classes, class_order=classes,
            probabilities=probabilities,
        )
    return model, selected


def assess(model, rows, config, seed, device, use_amp, path, *, classes, test_classes,
           translated_images=(), paired_views=False, decision_threshold=None):
    labels = (*classes, "worms")
    loader = frame_loader(rows, config, device, labels, seed=seed, translated_images=translated_images,
                          paired_views=paired_views)
    truth, predicted, probabilities = predict(model, loader, device, use_amp)
    if decision_threshold is not None:
        predicted = (probabilities[:, 1].numpy() >= decision_threshold).astype(int)
    records = [
        {"sample_id": row["sample_id"], "truth": labels[actual], "predicted": classes[guess],
         "probabilities": scores}
        for row, actual, guess, scores in zip(rows, truth, predicted, probabilities.tolist(), strict=True)
    ]
    pathology_by_source = {}
    if tuple(classes) == BINARY_CLASSES:
        support = Counter()
        detected = Counter()
        for row, record in zip(rows, records, strict=True):
            record["source_label"] = row["source_label"]
            if record["truth"] == "pathology":
                subtype = row["source_label"]
                support[subtype] += 1
                detected[subtype] += record["predicted"] == "pathology"
        pathology_by_source = {
            "pathology_by_source_label": {
                subtype: {"support": count, "detected": detected[subtype], "recall": detected[subtype] / count}
                for subtype, count in sorted(support.items())
            },
        }
    write_json(path, records)
    diagnostic = truth == labels.index("worms")
    return {
        **classification_scores(truth[~diagnostic], predicted[~diagnostic], test_classes, class_order=classes,
                                probabilities=probabilities.numpy()[~diagnostic]),
        **pathology_by_source,
        "worms_diagnostic": {
            "frames": int(diagnostic.sum()),
            "predicted_counts": dict(Counter(classes[index] for index in predicted[diagnostic])),
        },
    }


def deltas(scores, reference):
    return {metric: scores[metric] - reference[metric] for metric in (*METRICS, *BINARY_METRICS, *PROBABILITY_METRICS)
            if metric in scores and metric in reference}


def aggregate(seeds, variants):
    def summary(scores):
        return {metric: {"mean": mean(x[metric] for x in scores),
                         "sd": stdev(x[metric] for x in scores) if len(scores) > 1 else None}
                for metric in (*METRICS, *BINARY_METRICS, *PROBABILITY_METRICS) if all(metric in x for x in scores)}

    native = [seed["native"]["test_original"] for seed in seeds.values()]
    result = {"native": summary(native)}
    for variant in variants:
        entries = [seed[variant] for seed in seeds.values()]
        result[variant] = {
            key: summary([entry[key] for entry in entries])
            for key in ("test_original", "test_translated", "native_on_translated",
                            "delta_full_pipeline", "delta_train_only", "delta_inference_only",
                            "test_paired", "delta_paired")
            if key in entries[0]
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


def reuse_scores(source, report, splits, restorers, device, precision, *, native_only=False):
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
        if native_only:
            reused[str(seed)] = selected
            continue
        for name, info in restorers.items():
            if name not in prior_seed or any(previous.get(key) != report.get(key)
                                             for key in ("mix_probability", "translation_split", "paired_views",
                                                         "mixed_translated_test")):
                continue
            before = previous["restorers"][name]
            if any(before.get(key) != info.get(key)
                   for key in ("sha256", "sampling_steps", "img2img_strength")):
                raise ValueError(f"Cannot reuse {name} with different translator weights or sampling")
            selected[name] = prior_seed[name]
        reused[str(seed)] = selected
    return reused


def run_comparison(train, validation, test, config, restorers, output, report, *, reuse_from=None,
                   translation_cache=None, cache_only=False, translation_subset_from=None,
                   reuse_native_only=False, full_aiims_rows=None):
    device = torch.device(config["device"] if config["device"] != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = config["training"]["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    precision = "bf16" if use_amp else "float32"
    report.update(device=str(device), classifier_precision=precision, by_seed={})
    spec = model_spec({"task": "anatomy", "model": config["model"]})
    classes = tuple(report["classes"])
    label_options = {"classes": classes, "test_classes": tuple(report["test_classes"])}
    report_path = output / "results.json"
    write_json(report_path, report)
    previous_hub = torch.hub.get_dir()
    torch.hub.set_dir(str(SRC4 / "outputs" / "torch_hub"))
    source_rows = train if report.get("translation_split") == "train" else train + validation + test
    mix_probability = report.get("mix_probability", 0.0)
    paired_views = report.get("paired_views", False)
    baseline_root = output if reuse_from is None else reuse_from
    try:
        if reuse_from is not None:
            splits = {"train": train, "validation": validation, "test": test}
            reused = reuse_scores(reuse_from, report, splits, restorers, device, precision,
                                  native_only=reuse_native_only)
            report.update(by_seed=reused, reused_from=str(reuse_from),
                          reused_variants={seed: list(scores) for seed, scores in reused.items()})
            write_json(report_path, report)
            print(f"Reusing completed results from {reuse_from}", flush=True)
        cache_entries = {}
        pending_variants = [variant for variant in restorers if any(
            variant not in report["by_seed"].get(str(seed), {}) for seed in config["seeds"]
        )]
        if translation_cache is not None and pending_variants:
            print("Checking translation cache for the selected frames", flush=True)
            shared_signature = {
                "version": 1,
                "input_sha256": input_digest(source_rows),
                "batch_size": config["translation_batch_size"],
                "seed": TRANSLATION_SEED,
                "torch": str(torch.__version__),
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                "translation_code": {name: sha256(SRC4 / name) for name in ("capsule_pilot.py", "inference.py")},
            }
            for variant in pending_variants:
                info = restorers[variant]
                signature = {**shared_signature, "checkpoint_sha256": info["sha256"],
                             "legacy_control": bool(info.get("legacy_control")),
                             "sampling_steps": info.get("sampling_steps"),
                             "img2img_strength": info.get("img2img_strength")}
                if info.get("legacy_cut"):
                    signature["legacy_cut"] = True
                if info.get("algorithm_sha256"):
                    signature["algorithm_sha256"] = info["algorithm_sha256"]
                entry = entry_path(translation_cache, signature)
                cache_entries[variant] = (entry, signature)
            report["translation_cache"] = {variant: str(entry) for variant, (entry, _) in cache_entries.items()}
            write_json(report_path, report)
            missing = [variant for variant, (entry, _) in cache_entries.items() if not entry.is_dir()]
            if cache_only and missing:
                raise FileNotFoundError(f"No matching cached translations for: {', '.join(missing)}")
            if cache_only:
                for entry, signature in cache_entries.values():
                    cached_rows(entry, signature, source_rows)
        for seed in config["seeds"]:
            if str(seed) in report["by_seed"]:
                continue
            seed_report = report["by_seed"][str(seed)] = {}
            work = output / f"seed_{seed}" / "native"
            model, scores = fit_classifier(train, validation, config, spec, seed, device, use_amp, work, **label_options)
            scores["test_original"] = assess(model, test, config, seed, device, use_amp,
                                             work / "test_original.json", **label_options,
                                             decision_threshold=scores.get("decision_threshold"))
            seed_report["native"] = scores
            del model
            write_json(report_path, report)

        for variant, info in restorers.items():
            pending = [seed for seed in config["seeds"] if variant not in report["by_seed"][str(seed)]]
            if not pending:
                continue
            sampling = {}
            if info.get("legacy_control"):
                sampling["legacy_control"] = True
            if info.get("legacy_cut"):
                sampling["legacy_cut"] = True
            if info.get("sampling_override"):
                sampling.update(steps=info["sampling_steps"], img2img_strength=info["img2img_strength"])

            def generate(destination):
                if info.get("method") == "lab_color":
                    from .lab_color import translate_lab

                    return translate_lab(source_rows, info["path"], destination)
                if translation_subset_from is not None:
                    prior = json.loads((translation_subset_from / "results.json").read_text(encoding="utf-8"))
                    prior_split = json.loads((translation_subset_from / "splits.json").read_text(encoding="utf-8"))
                    split_names = ("train",) if prior.get("translation_split") == "train" else ("train", "validation", "test")
                    prior_rows = [row for key in split_names for row in prior_split[key]]
                    prior_entry = Path(prior["translation_cache"][variant])
                    prior_signature = json.loads((prior_entry / "mapping.json").read_text(encoding="utf-8"))["signature"]
                    if any(prior_signature[key] != signature[key] for key in signature if key != "input_sha256"):
                        raise ValueError("Existing translation cache uses different weights or inference settings")
                    prior_frames = cached_rows(prior_entry, prior_signature, prior_rows)
                    lookup = {(row["sample_id"], row["image"]): mapped["image"]
                              for row, mapped in zip(prior_rows, prior_frames, strict=True)}
                    destination.mkdir()
                    copied = []
                    for index, row in enumerate(source_rows):
                        path = destination / f"{index:05d}.png"
                        existing = lookup[row["sample_id"], row["image"]]
                        try:
                            path.hardlink_to(existing)
                        except OSError:
                            copyfile(existing, path)
                        copied.append(dict(row, image=str(path)))
                    print(f"Reused {len(copied)} translated frames from {prior_entry}", flush=True)
                    return copied
                if info.get("legacy_cut") and entry is not None and len(source_rows) > len(train):
                    train_signature = {**signature, "input_sha256": input_digest(train)}
                    train_entry = entry_path(translation_cache, train_signature)
                    if train_entry.is_dir():
                        existing = cached_rows(train_entry, train_signature, train)
                        print(f"Reusing {len(existing)} translated training frames for {variant}", flush=True)
                        destination.mkdir()
                        held_out_dir = destination / "held_out"
                        held_out = translate_rows(
                            source_rows[len(train):], Path(info["path"]), device, held_out_dir,
                            config["translation_batch_size"], **sampling,
                        )
                        combined = []
                        for index, row in enumerate(existing + held_out):
                            path = destination / f"{index:05d}.png"
                            if index < len(existing):
                                try:
                                    path.hardlink_to(row["image"])
                                except OSError:
                                    copyfile(row["image"], path)
                            else:
                                Path(row["image"]).replace(path)
                            combined.append(dict(row, image=str(path)))
                        held_out_dir.rmdir()
                        return combined
                return translate_rows(
                    source_rows, Path(info["path"]), device, destination,
                    config["translation_batch_size"], **sampling,
                )

            entry, signature = cache_entries.get(variant, (None, None))
            with translated_rows(output, variant, source_rows, generate, entry=entry,
                                 signature=signature, cache_only=cache_only) as generated:
                translated_train = generated[:len(train)]
                translated_val = generated[len(train):len(train) + len(validation)]
                translated_test = generated[len(train) + len(validation):]
                fit_train, fit_val = translated_train, translated_val
                fit_options = label_options
                if mix_probability or paired_views:
                    fit_train, fit_val = train, validation
                    fit_options = {
                        **label_options,
                        "translated_images": [row["image"] for row in translated_train],
                        "mix_probability": mix_probability,
                        "paired_views": paired_views,
                        "translated_validation_images": [row["image"] for row in translated_val] if paired_views else (),
                    }
                for seed in pending:
                    seed_report = report["by_seed"][str(seed)]
                    work = output / f"seed_{seed}" / variant
                    base = seed_report["native"]["test_original"]
                    model, scores = fit_classifier(fit_train, fit_val, config, spec, seed, device,
                                                   use_amp, work, **fit_options)
                    scores["test_original"] = assess(model, test, config, seed, device, use_amp,
                                                     work / "test_original.json", **label_options,
                                                     decision_threshold=scores.get("decision_threshold"))
                    scores["delta_train_only"] = deltas(scores["test_original"], base)
                    if paired_views:
                        scores["test_paired"] = assess(
                            model, test, config, seed, device, use_amp, work / "test_paired.json",
                            translated_images=[row["image"] for row in translated_test], paired_views=True,
                            **label_options, decision_threshold=scores.get("decision_threshold"),
                        )
                        scores["delta_paired"] = deltas(scores["test_paired"], base)
                    elif not mix_probability or report.get("mixed_translated_test"):
                        scores["test_translated"] = assess(model, translated_test, config, seed, device, use_amp,
                                                           work / "test_translated.json", **label_options,
                                                           decision_threshold=scores.get("decision_threshold"))
                        native = build_model(spec, len(classes), initialize=False).to(device)
                        baseline = baseline_root / f"seed_{seed}" / "native" / "best.pt"
                        checkpoint_module(native).load_state_dict(
                            torch.load(baseline, map_location="cpu", weights_only=True)["model"])
                        scores["native_on_translated"] = assess(native, translated_test, config, seed, device, use_amp,
                                                                work / "native_on_translated.json", **label_options,
                                                                decision_threshold=seed_report["native"].get("decision_threshold"))
                        scores["delta_full_pipeline"] = deltas(scores["test_translated"], base)
                        scores["delta_inference_only"] = deltas(scores["native_on_translated"], base)
                        del native
                    seed_report[variant] = scores
                    del model
                    write_json(report_path, report)
        if full_aiims_rows is not None:
            for seed in config["seeds"]:
                reused_variants = report.get("reused_variants", {}).get(str(seed), [])
                for variant, scores in report["by_seed"][str(seed)].items():
                    model = build_model(spec, len(classes), initialize=False).to(device)
                    root = baseline_root if variant in reused_variants else output
                    weight = root / f"seed_{seed}" / variant / "best.pt"
                    checkpoint_module(model).load_state_dict(
                        torch.load(weight, map_location="cpu", weights_only=True)["model"])
                    scores["full_aiims_original"] = assess(
                        model, full_aiims_rows, config, seed, device, use_amp,
                        output / f"seed_{seed}_{variant}_full_aiims.json", **label_options,
                        decision_threshold=scores.get("decision_threshold"),
                    )
                    print(f"{seed}/{variant}: full AIIMS macro-F1 {scores['full_aiims_original']['macro_f1']:.4f}",
                          flush=True)
                    del model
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
    if training.get("binary_monitor", "macro_f1") not in ("macro_f1", "average_precision"):
        raise ValueError("training.binary_monitor must be macro_f1 or average_precision")
    min_delta = training.get("min_delta", 0.0)
    if type(min_delta) not in (int, float) or not 0 <= min_delta < 1:
        raise ValueError("training.min_delta must be in [0, 1)")
    if not isinstance(training.get("color_jitter", True), bool):
        raise ValueError("training.color_jitter must be true or false")
    if training.get("sampling", "shuffle") not in ("shuffle", "balanced_recordings"):
        raise ValueError("training.sampling must be shuffle or balanced_recordings")
    if min(training["epochs"], training["patience"], training["batch_size"], config["translation_batch_size"]) < 1:
        raise ValueError("Epochs, patience and batch sizes must be positive")
    if training["num_workers"] < 0 or config["image_size"] < 32:
        raise ValueError("Expected nonnegative workers and image_size of at least 32")
    if config["model"].get("architecture") == "gastronet" and config["image_size"] % 14:
        raise ValueError("GastroNet image_size must be divisible by 14")
    seeds = config["seeds"]
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct, nonnegative integer seeds")


def cap_evaluation_normal(rows, seed):
    counts = Counter(row["anatomy"] for row in rows
                     if row["anatomy"] not in ("normal", "worms") and row["split"] != "diagnostic")
    normal = [row for row in rows if row["anatomy"] == "normal"]
    limit = max(counts.values(), default=len(normal))
    selected = {row["sample_id"] for row in sorted(
        normal, key=lambda row: (seed_for(seed, row["sample_id"]), row["sample_id"])
    )[:limit]}
    return [row for row in rows if row["anatomy"] != "normal" or row["sample_id"] in selected]


def run(manifest, aiims, grid, output, config, *, prepare_only=False, first_fastcut=None,
        grid_variants=None, reuse_from=None, translators=(), unet_sampling=(), june_unet=None,
        exclude_normal=False, shared_classes_only=False, cv2024=None, native_only=False, binary=False,
        translation_cache=None, cache_only=False, mix_probability=None, translate_train_only=False,
        paired_views=False, june_fastcut=None, cap_normal_evaluation=False, translation_subset_from=None,
        reuse_native_only=False, lab_color=None, full_aiims_report=False,
        legacy_fastcuts=(), mixed_translated_test=False):
    if reuse_native_only and reuse_from is None:
        raise ValueError("Reuse of native results requires --reuse-from")
    if translation_subset_from is not None and (translation_cache is None or cache_only or native_only):
        raise ValueError("Translation subset reuse needs an enabled writable translation cache and a translator")
    if native_only and (grid is not None or first_fastcut or translators or unet_sampling or june_unet or june_fastcut or lab_color or reuse_from or legacy_fastcuts):
        raise ValueError("native_only cannot be combined with translator options or reuse_from")
    if binary and exclude_normal:
        raise ValueError("Binary classification requires normal frames")
    if mix_probability is not None and (native_only or not 0 < mix_probability <= 1):
        raise ValueError("Training with translated frames requires a translator and a probability in (0, 1]")
    if translate_train_only and mix_probability is None:
        raise ValueError("Training-only translation requires mixed training")
    if mixed_translated_test and (mix_probability is None or translate_train_only):
        raise ValueError("Testing a mixture on translated frames requires mixed training and cached test translations")
    if paired_views and (native_only or mix_probability is not None):
        raise ValueError("Paired views require a translator and cannot be combined with mixed training")
    if cache_only and translation_cache is None:
        translation_cache = DEFAULT_TRANSLATION_CACHE
    if translation_cache is not None:
        translation_cache = output_path(translation_cache)
    if shared_classes_only and "shared_classes_batch_size" in config["training"]:
        training = config["training"]
        config = {**config, "training": {**training, "batch_size": training["shared_classes_batch_size"]}}
    validate_config(config)
    output = output_path(output)
    manifest_digest = sha256(manifest)
    rows = read_manifest(manifest)
    test = aiims_test(aiims.resolve())
    pool, ambiguous = kvasir_pool(rows)
    train, validation = grouped_train_validation(pool, config["split_seed"])
    if cv2024 is not None:
        train, validation, removed = cv2024_development(
            cv2024, test, config["split_seed"], validation_groups={row["group_id"] for row in validation},
            cap_normal=not exclude_normal,
        )
    classes, test_classes = CLASSES, TEST_CLASSES
    if exclude_normal:
        train, validation, test = ([row for row in split if row["anatomy"] != "normal"]
                                   for split in (train, validation, test))
        classes = tuple(label for label in CLASSES if label != "normal")
        test_classes = tuple(label for label in TEST_CLASSES if label != "normal")
    if shared_classes_only:
        coverage = [{row["anatomy"] for row in split} for split in (train, validation, test)]
        shared = set(test_classes).intersection(*coverage)
        if len(shared) < 2:
            raise ValueError("At least two scored classes must be present in all three splits")
        classes = test_classes = tuple(label for label in test_classes if label in shared)
        train, validation, test = ([row for row in split if row["anatomy"] in shared]
                                   for split in (train, validation, test))
    full_aiims_rows = test if full_aiims_report else None
    capped = None
    if cap_normal_evaluation:
        original_sizes = len(validation), len(test)
        validation = cap_evaluation_normal(validation, config["split_seed"])
        test = cap_evaluation_normal(test, config["split_seed"])
        capped = {"validation": original_sizes[0] - len(validation), "test": original_sizes[1] - len(test)}
    if binary:
        eligible = set(TEST_CLASSES) | {"blood_hematin"}

        def binary_rows(rows):
            mapped = []
            for row in rows:
                label = row["anatomy"]
                if row["split"] == "diagnostic":
                    mapped.append(dict(row, source_label=label))
                elif label in eligible:
                    mapped.append(dict(row, source_label=label, anatomy="normal" if label == "normal" else "pathology"))
            return mapped

        train, validation, test = map(binary_rows, (train, validation, test))
        if full_aiims_rows is not None:
            full_aiims_rows = binary_rows(full_aiims_rows)
        classes = test_classes = BINARY_CLASSES
        for split, frames in (("train", train), ("validation", validation), ("test", test)):
            scored_classes = {row["anatomy"] for row in frames if row["split"] != "diagnostic"}
            if scored_classes != set(BINARY_CLASSES):
                raise ValueError(f"Binary {split} must contain both normal and pathology frames")
    restorers = {} if prepare_only else fastcut_checkpoints(
        grid, rows, manifest_digest, first_fastcut=first_fastcut, grid_variants=grid_variants,
    )
    if not prepare_only and not native_only:
        if lab_color is not None:
            profile = lab_color.resolve()
            restorers["lab_color"] = {
                "path": str(profile), "sha256": sha256(profile), "method": "lab_color",
                "algorithm_sha256": sha256(SRC4 / "lab_color.py"), "sampling_steps": None,
            }
        fastcuts = ([("fastcut_june", june_fastcut)] if june_fastcut is not None else []) + list(legacy_fastcuts)
        for name, value in fastcuts:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in {"native", "unet_june", *restorers}:
                raise ValueError(f"Invalid or duplicate FastCUT name: {name}")
            path = Path(value).resolve()
            state = read_legacy_cut(path)
            restorers[name] = {
                "path": str(path), "sha256": sha256(path), "epoch": state["epoch"],
                "method": "fastcut", "legacy_cut": True, "size": state["config"]["data"]["image_size"],
                "sampling_steps": 1,
            }
            del state
        if june_unet is not None:
            path = june_unet.resolve()
            state = read_legacy_control(path)
            diffusion = state["config"]["diffusion"]
            restorers["unet_june"] = {
                "path": str(path), "sha256": sha256(path), "epoch": state["epoch"], "training_steps": state["step"],
                "method": "unet", "legacy_control": True, "size": state["config"]["data"]["image_size"],
                "sampling_steps": diffusion["sample_steps"], "img2img_strength": diffusion["img2img_strength"],
            }
            del state
        restorers.update(named_checkpoints(translators, {"native", *restorers}))
        apply_unet_sampling(restorers, unet_sampling)
        if not restorers:
            raise ValueError("Provide at least one translator checkpoint")
    test_scored = [row for row in test if row["split"] == "test"]
    diagnostic = [row for row in test if row["split"] == "diagnostic"]
    report = {
        "status": "prepared" if prepare_only else "running",
        "protocol": f"kvasir{len(classes)}_aiims{len(test_classes)}",
        "checkpoint_selection": f"{binary_monitor(config, classes)}_on_shared_validation_classes",
        "config": config, "restorers": restorers,
        "inputs": {"manifest": str(manifest.resolve()), "manifest_sha256": manifest_digest,
                   "aiims": str(aiims.resolve())},
        "classes": list(classes), "test_classes": list(test_classes),
        "probability_class_order": list(classes), "excluded_ambiguous_kvasir_frames": ambiguous,
        "splits": {"train": describe(train), "validation": describe(validation), "test": describe(test_scored),
                   "worms_diagnostic": describe(diagnostic)},
    }
    if cv2024 is not None:
        report["protocol"] = f"cv2024_{len(classes)}_aiims{len(test_classes)}"
        report["inputs"]["cv2024"] = str(cv2024.resolve())
        report["cv2024_development"] = {
            "grouping": {"KVASIR": "recording", "SEE-AI": "train_only", "KID": "validation_only",
                         "AIIMS": "test_only"},
            "removed": removed,
        }
    if capped is not None:
        report["normal_removed_from_evaluation"] = capped
    if binary:
        report["protocol"] = "binary_" + report["protocol"]
        if binary_monitor(config, classes) == "average_precision":
            report["binary_decision"] = {"positive_class": "pathology", "threshold": "max_validation_mcc",
                                         "tie": "pathology"}
        else:
            report["binary_decision"] = {"positive_class": "pathology", "threshold": 0.5, "tie": "normal"}
    if mix_probability is not None:
        report["mix_probability"] = mix_probability
    if translate_train_only:
        report["translation_split"] = "train"
    if mixed_translated_test:
        report["mixed_translated_test"] = True
    if paired_views:
        report["paired_views"] = True
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "splits.json", {"train": train, "validation": validation, "test": test})
    if prepare_only:
        report_path = output / "results.json"
        write_json(report_path, report)
        return report_path
    return run_comparison(train, validation, test, config, restorers, output, report,
                          reuse_from=reuse_from.resolve() if reuse_from is not None else None,
                          translation_cache=translation_cache, cache_only=cache_only,
                          translation_subset_from=translation_subset_from, reuse_native_only=reuse_native_only,
                          full_aiims_rows=full_aiims_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--aiims", type=Path, required=True, help="Extracted CV2024 test with class folders")
    parser.add_argument("--cv2024", type=Path, help="Extracted CV2024 Dataset folder for classifier development")
    parser.add_argument("--fastcut-grid", type=Path, help="Directory containing the four completed FastCUT variants")
    parser.add_argument("--fastcut-variant", action="append", choices=VARIANTS, help="Select a grid variant; repeat to select more")
    parser.add_argument("--first-fastcut", type=Path, help="Optional first FastCUT checkpoint for comparison")
    parser.add_argument("--translator", nargs=2, action="append", default=[], metavar=("NAME", "CHECKPOINT"),
                        help="Named SRC4 CE-to-ENDO checkpoint. Repeat to compare multiple models.")
    parser.add_argument("--june-unet", type=Path, help="Archived June ControlNet checkpoint")
    parser.add_argument("--june-fastcut", type=Path, help="Archived FastCUT checkpoint")
    parser.add_argument("--legacy-fastcut", action="append", nargs=2, default=[], metavar=("NAME", "CHECKPOINT"))
    parser.add_argument("--lab-color", type=Path, help="Fitted HyperKvasir CIELAB reference profile")
    parser.add_argument("--full-aiims-report", action="store_true", help="Also evaluate saved classifiers on all original AIIMS frames")
    parser.add_argument("--exclude-normal", action="store_true", help="Exclude normal frames and the normal output class")
    parser.add_argument("--shared-classes-only", action="store_true",
                        help="Train, validate and test on the same classes present in all three splits")
    parser.add_argument("--cap-normal-evaluation", action="store_true")
    parser.add_argument("--translation-subset-from", type=Path)
    parser.add_argument("--unet-sampling", nargs=3, action="append", default=[], metavar=("NAME", "STRENGTH", "STEPS"),
                        help="Override img2img strength and DDIM steps for a named U-Net checkpoint")
    parser.add_argument("--reuse-from", type=Path, help="Reuse completed scores and native checkpoint from a matching run")
    parser.add_argument("--reuse-native-only", action="store_true", help="Reuse the baseline and train the translator variants")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--prepare-only", action="store_true", help="Validate data and save the split without training")
    parser.add_argument("--native-only", action="store_true", help="Train and test only on original frames")
    parser.add_argument("--binary", action="store_true", help="Classify normal frames versus pathology")
    parser.add_argument("--translation-cache", type=Path, default=DEFAULT_TRANSLATION_CACHE,
                        help="Directory for reusable translated frames")
    parser.add_argument("--require-cached-translations", action="store_true",
                        help="Require existing translated frames and never run translation")
    parser.add_argument("--mix-translated-probability", type=float,
                        help="Probability in (0, 1] of using a translated training frame; validate and test on originals")
    parser.add_argument("--translate-train-only", action="store_true",
                        help="Generate and cache only training frames for mixed training")
    parser.add_argument("--mixed-translated-test", action="store_true",
                        help="Also test mixed-training classifiers on translated copies of AIIMS frames")
    parser.add_argument("--paired-views", action="store_true",
                        help="Train with both views and average their probabilities at validation and test time")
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
              translators=args.translator, unet_sampling=args.unet_sampling, june_unet=args.june_unet,
              exclude_normal=args.exclude_normal, shared_classes_only=args.shared_classes_only,
              cv2024=args.cv2024, native_only=args.native_only, binary=args.binary,
              translation_cache=args.translation_cache, cache_only=args.require_cached_translations,
              mix_probability=args.mix_translated_probability, translate_train_only=args.translate_train_only,
              paired_views=args.paired_views, june_fastcut=args.june_fastcut,
              cap_normal_evaluation=args.cap_normal_evaluation,
              translation_subset_from=args.translation_subset_from, reuse_native_only=args.reuse_native_only,
              lab_color=args.lab_color, full_aiims_report=args.full_aiims_report,
              legacy_fastcuts=args.legacy_fastcut, mixed_translated_test=args.mixed_translated_test), flush=True)


if __name__ == "__main__":
    main()
