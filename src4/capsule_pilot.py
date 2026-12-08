"""Compare CE training representations on shared CE splits."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import torch
import yaml
from PIL import Image

from benchamarks.shared.experiment import write_json
from benchamarks.shared.manifest import read_manifest
from benchamarks.shared.metrics import evaluate, paired_effect, summarize
from benchamarks.shared.tasks import Task, read_image
from benchamarks.shared.training import GroupSampler, load_expert, train

from .benchmark import DEFAULT_CONFIG, _fit_groups, _rgb
from .capsule_folds import recording_folds, summarize_split
from .capsule_pathology import CLASSES as PATHOLOGY_CLASSES, pathology_metrics, pathology_splits, split_details
from .data import decode_image, seed_for
from .inference import checked_restore, load_legacy_control_restorer, load_legacy_cut_restorer, load_restorer, read_checkpoint
from .paths import SRC4, output_path, sha256


METHODS = ("gan", "fastcut", "unet")
SEED = 42


class TranslatedTrainingTask(Task):
    def __init__(self, config, translated_rows):
        super().__init__(config)
        self.translated_rows = {row["sample_id"]: row for row in translated_rows}

    def training_pair(self, row, translator, device):
        return super().training_pair(self.translated_rows[row["sample_id"]], translator, device)


def cached_gan_rows(rows, mapping_path, *, manifest_hash, checkpoint_hash, steps):
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    expected = ("capsule_to_classic", "gan", manifest_hash, checkpoint_hash, steps, SEED)
    fields = ("direction", "method", "manifest_sha256", "checkpoint_sha256", "sampling_steps", "seed")
    if tuple(mapping.get(field) for field in fields) != expected:
        raise ValueError("GAN cache does not match the checkpoint, manifest or sampling settings")
    translated = []
    for row in rows:
        with Image.open(row["image"]) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256(str((rgb.height, rgb.width, 3)).encode("ascii"))
            digest.update(rgb.tobytes())
        key = digest.hexdigest()
        record = mapping["records"].get(key, {})
        path = mapping_path.parent / f"{key}.png"
        if row["sample_id"] not in record.get("sample_ids", []) or sha256(path) != record["sha256"]:
            raise ValueError(f"Missing or invalid cached GAN output for {row['sample_id']}")
        translated.append({**row, "image": str(path)})
    return translated


@torch.inference_mode()
def translate_rows(rows, checkpoint, device, destination, batch_size, *, bf16=False,
                   steps=None, img2img_strength=None, legacy_control=False, legacy_cut=False):
    destination.mkdir()
    load = load_legacy_cut_restorer if legacy_cut else load_legacy_control_restorer if legacy_control else load_restorer
    restorer = load(checkpoint, device)
    steps = restorer.sampling_steps if steps is None else steps
    restore_options = {} if img2img_strength is None else {"img2img_strength": img2img_strength}
    if bf16:
        restorer.model.to(memory_format=torch.channels_last)
    translated = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prepared, fields, sizes = [], [], []
        for row in batch:
            image = read_image(row)
            source, field = restorer.prepare_image(image)
            prepared.append(source)
            fields.append(field)
            sizes.append(image.shape[-2:])
        seed = seed_for(SEED, batch[0]["sample_id"])
        inputs = torch.cat(prepared)
        if bf16:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            prediction = checked_restore(restorer.model, inputs, steps, seed, **restore_options)
        for index, (row, frame, field, size) in enumerate(zip(batch, prediction.split(1), fields, sizes), start):
            path = destination / f"{index:05d}.png"
            Image.fromarray(_rgb(decode_image(frame, field, size))).save(path, compress_level=1)
            translated.append({**row, "image": str(path)})
        if len(translated) % (batch_size * 25) == 0 or len(translated) == len(rows):
            print(f"{restorer.method}: {destination.name} {len(translated)}/{len(rows)} CE frames", flush=True)
    return translated


def previous_training_rows(rows, frames_dir):
    paths = sorted(frames_dir.glob("*.png"))
    if [path.name for path in paths] != [f"{index:05d}.png" for index in range(len(rows))]:
        raise ValueError(f"Previous pilot has an incomplete translation cache: {frames_dir}")
    return [{**row, "image": str(path)} for row, path in zip(rows, paths)]


def read_original_pilot(original, report, task):
    previous = json.loads((original / "results.json").read_text(encoding="utf-8"))
    if (
        previous["validation_format"] != "original_ce" or previous["test_format"] != "original_ce"
        or set(previous["results"]) != {"native", *METHODS}
    ):
        raise ValueError("A complete original-CE pilot is required")
    for key in ("seed", "device", "manifest_sha256", "model", "training_settings", "training_frames",
                "sampled_training_frames", "validation_frames", "test_frames", "translation_batch_size"):
        if previous[key] != report[key]:
            raise ValueError(f"Original pilot differs in {key}")
    for method in METHODS:
        for key in ("sha256", "sampling_steps", "translation_precision"):
            if previous["restorers"][method][key] != report["restorers"][method][key]:
                raise ValueError(f"Original pilot differs in {method} {key}")
    state = torch.load(original / "native/best.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["classes"] != task.classes or state["image_size"] != task.size:
        raise ValueError("Original pilot used different classifier inputs or labels")
    return previous


def sampled_training_rows(training, budget):
    sampler = GroupSampler(training, SEED)
    draws = budget["epochs"] * budget["steps_per_epoch"] * budget["batch_size"]
    sampled_ids = {sampler.draw()["sample_id"] for _ in range(draws)}
    return [row for row in training if row["sample_id"] in sampled_ids]


def fit_variant(task, config, training, validation, test, device, work, variant, digest,
                *, translated_training=None, original_test=None):
    training_task = task if translated_training is None else TranslatedTrainingTask(
        dict(config, task=task.name), translated_training,
    )
    checkpoint = work / "best.pt"
    history = train(training_task, training, [], validation, None, config["training"], SEED, device, 0.5,
                    checkpoint, "capsule", variant, digest)
    write_json(work / "validation.json", history)
    predict = load_expert({"kind": "trained", "checkpoint": str(checkpoint)}, task, "capsule",
                          device, work, digest, source_only=False)
    frames = evaluate(task, predict, test, device, 0.5)
    write_json(work / "test.json", frames)
    selected = max(history, key=lambda record: record["validation"]["macro_f1"])
    result = {"selected_epoch": selected["epoch"], "validation": selected["validation"], "test": summarize(task, frames)}
    pathology = config["task"] == "pathology"
    if pathology:
        result["test"].update(pathology_metrics(frames))
    if original_test is not None:
        original_frames = evaluate(task, predict, original_test, device, 0.5)
        result["original_ce_test"] = summarize(task, original_frames)
        if pathology:
            result["original_ce_test"].update(pathology_metrics(original_frames))
            write_json(work / "original_ce_test.json", original_frames)
    return result, frames


def run_folds(task, config, development, folds, checkpoints, output, report, *, gan_cache, matched):
    device = torch.device(report["device"])
    digest = report["manifest_sha256"]
    batch_size = report["translation_batch_size"]
    sampled_by_fold = [sampled_training_rows(fold.train, config["training"]) for fold in folds]
    used_ids = {row["sample_id"] for rows in sampled_by_fold for row in rows}
    rows_to_translate = sorted(
        (row for row in development if matched or row["sample_id"] in used_ids),
        key=lambda row: row["sample_id"],
    )
    expected = sorted((row["sample_id"], row["group_id"]) for row in development)
    report_path = output / "results.json"
    for variant in ("native", *report["restorers"]):
        translated = {}
        if variant == "gan" and gan_cache is not None:
            info = report["restorers"][variant]
            cached = cached_gan_rows(rows_to_translate, gan_cache.resolve(), manifest_hash=digest,
                                     checkpoint_hash=info["sha256"], steps=info["sampling_steps"])
            translated = {row["sample_id"]: row for row in cached}
            info["reused_cache"] = str(gan_cache.resolve())
        elif variant != "native":
            frames_dir = output / "translations" / variant
            frames_dir.parent.mkdir(exist_ok=True)
            generated = translate_rows(rows_to_translate, checkpoints[variant], device, frames_dir, batch_size,
                                       bf16=report["restorers"][variant]["translation_precision"] == "bf16")
            translated = {row["sample_id"]: row for row in generated}

        out_of_fold, fold_scores = [], []
        for fold, sampled, fold_report in zip(folds, sampled_by_fold, report["folds"]):
            work = output / f"fold_{fold.number:02d}" / variant
            work.mkdir(parents=True)
            train_images = [translated[row["sample_id"]] for row in sampled] if translated else None
            val_rows, test_rows = fold.validation, fold.test
            has_matched_test = matched and bool(translated)
            if has_matched_test:
                val_rows = [translated[row["sample_id"]] for row in val_rows]
                test_rows = [translated[row["sample_id"]] for row in test_rows]
            print(f"Starting fold {fold.number}/{len(folds)}: {variant}", flush=True)
            result, frames = fit_variant(
                task, config, fold.train, val_rows, test_rows, device, work, variant, digest,
                translated_training=train_images, original_test=fold.test if has_matched_test else None,
            )
            out_of_fold.extend(frames)
            fold_scores.append(result["test"]["macro_f1"])
            fold_report["results"][variant] = result
            write_json(report_path, report)

        if sorted((row["sample_id"], row["group_id"]) for row in out_of_fold) != expected:
            raise ValueError(f"Invalid out-of-fold predictions for {variant}")
        summary = {"fold_macro_f1": fold_scores, "mean_macro_f1": mean(fold_scores),
                   "stdev_macro_f1": stdev(fold_scores), "pooled_out_of_fold": summarize(task, out_of_fold)}
        if variant != "native":
            baseline_scores = report["results"]["native"]["fold_macro_f1"]
            summary["mean_delta_vs_native"] = mean(score - base for score, base in zip(fold_scores, baseline_scores))
        report["results"][variant] = summary
        write_json(report_path, report)
    return report_path


def run(manifest, checkpoints, output, *, config_path=DEFAULT_CONFIG, gan_cache=None, batch_size=8,
        matched=False, matched_from=None, k_fold=False, checkpoint_methods=None):
    if batch_size < 1:
        raise ValueError("Translation batch size must be positive")
    if k_fold and matched_from is not None:
        raise ValueError("5-fold CV uses new training partitions and cannot reuse a single pilot")
    methods = {name: name for name in METHODS} if checkpoint_methods is None else checkpoint_methods
    if not methods or "native" in methods or any(not name.isidentifier() for name in methods):
        raise ValueError("Restoration variants need unique Python identifier names besides native")
    if matched_from is not None and methods != {name: name for name in METHODS}:
        raise ValueError("Reusing an original pilot requires the standard restoration variants")
    if gan_cache is not None and methods.get("gan") != "gan":
        raise ValueError("A GAN cache requires the standard gan variant")
    manifest = manifest.resolve()
    digest = sha256(manifest)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pathology = config["task"] == "pathology"
    if config["task"] not in {"anatomy", "pathology"}:
        raise ValueError("The capsule pilot expects anatomy or pathology classification")
    if pathology and tuple(config["classes"]) != PATHOLOGY_CLASSES:
        raise ValueError("Pathology classes must be ordered as normal, pathology")
    device_name = config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    rows = read_manifest(manifest)
    # The shared task implements image classification with labels stored in the anatomy field.
    task = Task(dict(config, task="anatomy"))
    if pathology:
        training, validation, test = pathology_splits(rows, SEED)
    else:
        training = task.select(rows, "capsule", "expert_train")
        validation = task.select(rows, "capsule", "expert_val")
        test = task.select(rows, "capsule", "test")
    development = training + validation
    folds = recording_folds(development, test, task.classes, SEED) if k_fold else None
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    details = {}
    for variant, method in methods.items():
        path = checkpoints[variant].resolve()
        state = read_checkpoint(path)
        if state["config"]["method"] != method:
            raise ValueError(f"Expected a {method} checkpoint: {path}")
        _fit_groups(state["fit_groups"], state["manifest_sha256"], rows, digest)
        data = state["config"]["data"]
        details[variant] = {
            "checkpoint": str(path), "sha256": sha256(path), "epoch": state["epoch"],
            "method": method, "image_size": data["image_size"],
            "degradation_strength": [data["degradation"]["min_strength"], data["degradation"]["max_strength"]],
            "sampling_steps": state["config"]["sampling"]["steps"],
            "translation_precision": "bf16" if method == "unet" and use_bf16 else "float32",
        }
        del state

    matched = matched or matched_from is not None
    evaluation_format = "matched_ce" if matched else "original_ce"
    report = {
        "seed": SEED, "device": str(device), "manifest": str(manifest), "manifest_sha256": digest,
        "model": task.model_spec, "training_settings": config["training"],
        "validation_format": evaluation_format, "test_format": evaluation_format,
        "translation_batch_size": batch_size, "restorers": details, "results": {},
    }
    if pathology:
        report.update(task="pathology", classes=task.classes, splits={
            name: {**summarize_split(subset), **split_details(subset)}
            for name, subset in (("train", training), ("validation", validation), ("test", test))
        })
    if folds is not None:
        report.update(k_folds=len(folds), development=summarize_split(development),
                      original_ce_holdout=summarize_split(test))
        report["folds"] = [
            {"fold": fold.number, "train": summarize_split(fold.train),
             "validation": summarize_split(fold.validation), "test": summarize_split(fold.test), "results": {}}
            for fold in folds
        ]
    else:
        sampled_rows = sampled_training_rows(training, config["training"])
        report.update(training_frames=len(training), sampled_training_frames=len(sampled_rows),
                      validation_frames=len(validation), test_frames=len(test))
    baseline = None
    variants = ("native", *methods)
    if matched_from is not None:
        matched_from = matched_from.resolve()
        previous = read_original_pilot(matched_from, report, task)
        report["original_pilot"] = str(matched_from)
        report["results"]["native"] = previous["results"]["native"]
        baseline = json.loads((matched_from / "native/test.json").read_text(encoding="utf-8"))
        cache = previous["restorers"]["gan"].get("reused_cache")
        gan_cache = Path(cache) if cache else None
        variants = METHODS
    output = output_path(output)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    if folds is None:
        print(f"CE frames: train={len(training)}, sampled={len(sampled_rows)}, "
              f"validation={len(validation)}, test={len(test)}", flush=True)
    report_path = output / "results.json"
    write_json(report_path, report)
    previous_hub = torch.hub.get_dir()
    torch.hub.set_dir(str(SRC4 / "outputs" / "torch_hub"))
    try:
        if folds is not None:
            return run_folds(task, config, development, folds, checkpoints, output, report,
                             gan_cache=gan_cache, matched=matched)
        for variant in variants:
            work = output / variant
            work.mkdir()
            inputs = None
            val_inputs, test_inputs = validation, test
            print(f"Starting {variant}", flush=True)
            cached_gan = variant == "gan" and gan_cache is not None
            bf16 = variant != "native" and details[variant]["translation_precision"] == "bf16"
            if cached_gan:
                inputs = cached_gan_rows(
                    sampled_rows, gan_cache.resolve(), manifest_hash=digest,
                    checkpoint_hash=details[variant]["sha256"], steps=details[variant]["sampling_steps"],
                )
                report["restorers"][variant]["reused_cache"] = str(gan_cache.resolve())
            elif matched_from is not None:
                inputs = previous_training_rows(sampled_rows, matched_from / variant / "frames")
            elif variant != "native":
                inputs = translate_rows(sampled_rows, checkpoints[variant], device, work / "frames", batch_size, bf16=bf16)
            matched_variant = matched and variant != "native"
            if matched_variant:
                val_inputs = translate_rows(
                    validation, checkpoints[variant], device, work / "validation_frames",
                    1 if cached_gan else batch_size, bf16=bf16,
                )
                if cached_gan:
                    test_inputs = cached_gan_rows(
                        test, gan_cache.resolve(), manifest_hash=digest,
                        checkpoint_hash=details[variant]["sha256"], steps=details[variant]["sampling_steps"],
                    )
                else:
                    test_inputs = translate_rows(test, checkpoints[variant], device, work / "test_frames", batch_size, bf16=bf16)
            result, frames = fit_variant(
                task, config, training, val_inputs, test_inputs, device, work, variant, digest,
                translated_training=inputs, original_test=test if matched_variant else None,
            )
            if baseline is None:
                baseline = frames
            else:
                result["effect_vs_native"] = paired_effect(task, baseline, frames, SEED, config["bootstrap_repeats"])
                if pathology and matched_variant:
                    original_frames = json.loads((work / "original_ce_test.json").read_text(encoding="utf-8"))
                    result["effect_vs_native_on_original_ce"] = paired_effect(
                        task, baseline, original_frames, SEED, config["bootstrap_repeats"],
                    )
            report["results"][variant] = result
            write_json(report_path, report)
            test_format = "matched_ce" if matched_variant else "original_ce"
            print(f"{variant}: {test_format} test macro-F1 = {result['test']['macro_f1']:.6f}", flush=True)
    finally:
        torch.hub.set_dir(previous_hub)
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gan-cache", type=Path)
    parser.add_argument("--k-fold", action="store_true", help="Use five group-stratified development folds")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--matched", action="store_true", help="Translate validation and test for each translated training variant")
    formats.add_argument("--matched-from", type=Path, help="Reuse a completed original-CE pilot and translate validation and test")
    parser.add_argument("--translation-batch-size", type=int, default=8)
    for method in METHODS:
        parser.add_argument(f"--{method}", type=Path, required=True)
    args = parser.parse_args()
    if args.k_fold and args.matched_from is not None:
        parser.error("--k-fold cannot use --matched-from")
    torch.set_num_threads(4)
    print(run(
        args.manifest, {method: getattr(args, method) for method in METHODS}, args.output,
        config_path=args.config, gan_cache=args.gan_cache, batch_size=args.translation_batch_size,
        matched=args.matched, matched_from=args.matched_from, k_fold=args.k_fold,
    ), flush=True)


if __name__ == "__main__":
    main()
