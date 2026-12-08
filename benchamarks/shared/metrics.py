"""Paired comparisons with equal group weights and cluster bootstrap intervals."""

from collections import defaultdict

import numpy as np
import torch

from .polyp_metrics import paired_polyp_effect, summarize_polyp


def ratio(a, b):
    return a / b if b else None


def frame_metrics(task, prediction, target, threshold):
    if task.name in ("anatomy", "polyp"):
        probabilities = prediction.flatten().tolist()
        decision = int(probabilities[1] >= threshold) if task.name == "polyp" else int(prediction.argmax(1).item())
        return {"truth": int(target), "predicted": decision, "probabilities": probabilities}
    pred = prediction[0].cpu() >= threshold
    target = target.bool()
    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    tn = int((~pred & ~target).sum())
    return dict(dice=ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
                iou=ratio(tp, tp + fp + fn) if tp + fn else None,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                specificity=ratio(tn, tn + fp),
                negative_frame_alarm=float(fp > 0) if not tp + fn else None)


def _mean_defined(values):
    valid = [x for x in values if x is not None]
    return sum(valid) / len(valid) if valid else None


def groups_for(task, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row["scores"])
    summaries = {}
    for group, scores in grouped.items():
        if task.name == "anatomy":
            matrix = np.zeros((len(task.classes), len(task.classes)), dtype=float)
            for entry in scores:
                matrix[entry["truth"], entry["predicted"]] += 1
            summaries[group] = matrix / len(scores)
        else:
            summaries[group] = {k: _mean_defined(s[k] for s in scores) for k in scores[0]}
    return summaries


def aggregate(task, summaries):
    if task.name == "segmentation":
        return {k: _mean_defined(s[k] for s in summaries) for k in summaries[0]}
    matrix = np.sum(summaries, axis=0)
    recalls, f1s = [], []
    for i in range(len(task.classes)):
        tp, actual, predicted = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        recalls.append(ratio(tp, actual))
        f1s.append(ratio(2 * tp, actual + predicted))
    return {"macro_f1": _mean_defined(f1s), "accuracy": float(matrix.trace() / matrix.sum()),
            **{f"recall/{k}": v for k, v in zip(task.classes, recalls)}}


def summarize(task, rows):
    if task.name == "polyp":
        return summarize_polyp(rows)
    return aggregate(task, list(groups_for(task, rows).values()))


def paired_effect(task, baseline, candidate, seed, repeats):
    if [(r["sample_id"], r["group_id"]) for r in baseline] != [
            (r["sample_id"], r["group_id"]) for r in candidate]:
        raise ValueError("A paired comparison needs exactly the same frames and groups")
    if task.name == "polyp":
        return paired_polyp_effect(baseline, candidate, seed, repeats)
    left, right = groups_for(task, baseline), groups_for(task, candidate)
    groups = sorted(left)
    key = primary_metric(task)
    first = aggregate(task, list(left.values()))
    second = aggregate(task, list(right.values()))
    delta = {k: second[k] - v if v is not None and second[k] is not None else None
             for k, v in first.items()}
    ci = None
    if task.name == "segmentation":
        groups = [g for g in groups if left[g][key] is not None and right[g][key] is not None]
    if len(groups) >= 2 and repeats:
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(repeats):
            selected = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
            if task.name == "anatomy" and not np.all(sum(left[g] for g in selected).sum(axis=1)):
                continue  # The fixed-class macro-F1 needs all classes in the draw.
            a = aggregate(task, [left[g] for g in selected])[key]
            b = aggregate(task, [right[g] for g in selected])[key]
            samples.append(b - a)
        if len(samples) >= 2:
            ci = np.quantile(samples, [.025, .975]).tolist()
    return {"delta": delta, "primary": key, "groups_for_primary": len(groups), "ci95": ci}


def primary_metric(task):
    if task.name == "polyp":
        return "pr_auc"
    return "dice" if task.name == "segmentation" else "macro_f1"


@torch.no_grad()
def evaluate(task, predict, rows, device, threshold, translator=None, panels=None):
    from .tasks import read_image

    results = []
    for index, row in enumerate(rows):
        image = read_image(row).to(device)
        target = task.target(row, image.shape[-2:])
        model_input = translator(image) if translator else image
        prediction = predict(model_input)
        if not torch.isfinite(prediction).all():
            raise ValueError(f"Non-finite predictions: {row['sample_id']}")
        results.append({k: row[k] for k in ("sample_id", "group_id", "study_id", "dataset")}
                       | {"scores": frame_metrics(task, prediction, target, threshold)})
        if panels and task.name == "segmentation" and index < panels[1]:
            from PIL import Image, ImageDraw
            from torchvision.transforms.functional import to_pil_image

            original = to_pil_image(image[0].cpu())
            translated = to_pil_image(model_input[0].cpu())
            overlay = np.array(translated)
            truth = target[0].numpy()
            predicted = prediction[0, 0].cpu().numpy() >= threshold
            overlay[truth & ~predicted] = (255, 0, 0)
            overlay[truth & predicted] = (0, 220, 0)
            overlay[~truth & predicted] = (255, 210, 0)
            w, h = original.size
            panel = Image.new("RGB", (3 * w, h + 22))
            draw = ImageDraw.Draw(panel)
            for col, (label, tile) in enumerate(zip(("Original", "Expert input", "TP green / FN red / FP yellow"),
                                                    (original, translated, Image.fromarray(overlay)))):
                panel.paste(tile, (w * col, 22))
                draw.text((w * col + 2, 3), label, fill="white")
            panels[0].mkdir(exist_ok=True)
            filename = f"{index:05d}.png"
            panel.save(panels[0] / filename)
            results[-1]["panel"] = f"{panels[0].name}/{filename}"
    return results
