"""Frame-level PR-AUC and validation thresholds for polyp classification."""

from collections import defaultdict

import numpy as np


def labels_and_probabilities(rows):
    labels = np.array([row["scores"]["truth"] for row in rows], dtype=bool)
    probabilities = np.array([row["scores"]["probabilities"][1] for row in rows])
    return labels, probabilities


def curve(labels, probabilities):
    # Evaluate each distinct threshold once, including all frames tied at it.
    order = np.argsort(-probabilities)
    scores = probabilities[order]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    tp = labels[order].cumsum()[ends]
    return scores[ends], tp, ends + 1 - tp


def select_threshold(rows):
    labels, probabilities = labels_and_probabilities(rows)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Threshold selection requires both validation classes")
    thresholds, tp, fp = curve(labels, probabilities)
    # Maximize Youden's J. Descending thresholds resolve ties in favor of specificity.
    best = tp * negatives - fp * positives
    index = np.argmax(best)
    if best[index] == 0:
        return float(np.nextafter(thresholds[0], np.inf))
    return float(thresholds[index])


def pr_auc(labels, probabilities):
    positives = int(labels.sum())
    if not 0 < positives < len(labels):
        return None
    _, tp, fp = curve(labels, probabilities)
    recall = np.r_[0., tp / positives]
    precision = np.r_[1., tp / (tp + fp)]
    return float(np.sum(np.diff(recall) * (precision[:-1] + precision[1:]) / 2))


def summarize_polyp(rows):
    labels, probabilities = labels_and_probabilities(rows)
    predicted = np.array([row["scores"]["predicted"] for row in rows], dtype=bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    tp = int((labels & predicted).sum())
    tn = int((~labels & ~predicted).sum())
    studies = defaultdict(list)
    for row, label, decision in zip(rows, labels, predicted):
        if label:
            studies[row["study_id"]].append(bool(decision))
    return {
        "pr_auc": pr_auc(labels, probabilities),
        "sensitivity": tp / positives if positives else None,
        "specificity": tn / negatives if negatives else None,
        "positive_frames": positives,
        "negative_frames": negatives,
        "positive_studies": len(studies),
        "positive_groups": len({row["group_id"] for row, label in zip(rows, labels) if label}),
        "per_positive_study": {
            study: {"positive_frames": len(values), "true_positives": sum(values),
                    "sensitivity": sum(values) / len(values)}
            for study, values in sorted(studies.items())
        },
    }


def paired_polyp_effect(baseline, candidate, seed, repeats):
    metrics = ("pr_auc", "sensitivity", "specificity")
    left, right = summarize_polyp(baseline), summarize_polyp(candidate)
    grouped = defaultdict(list)
    for index, row in enumerate(baseline):
        grouped[row["group_id"]].append(index)
    groups = [np.array(indices) for indices in grouped.values()]
    intervals = None
    if len(groups) >= 2 and repeats:
        rng = np.random.default_rng(seed)
        samples = []
        labels, original_scores = labels_and_probabilities(baseline)
        _, translated_scores = labels_and_probabilities(candidate)
        for _ in range(repeats):
            indices = np.concatenate([groups[group] for group in rng.integers(len(groups), size=len(groups))])
            first = pr_auc(labels[indices], original_scores[indices])
            second = pr_auc(labels[indices], translated_scores[indices])
            if first is not None and second is not None:
                samples.append(second - first)
        if len(samples) >= 2:
            intervals = np.quantile(samples, [.025, .975]).tolist()
    return {
        "delta": {key: right[key] - left[key] if left[key] is not None and right[key] is not None else None
                  for key in metrics},
        "primary": "pr_auc",
        "groups_for_primary": len(groups),
        "ci95": intervals,
    }
