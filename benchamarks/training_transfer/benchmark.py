"""Compare native, raw donor and translated donor training on an original target test."""

import json
from pathlib import Path

from ..shared.experiment import execute


def evaluate_direction(run, source, target, test):
    variants = run.config.get("variants", ["native", "raw_mix", "translated_mix"])
    allowed = {"native", "raw_mix", "translated_mix"}
    if (not isinstance(variants, list) or not variants
            or any(not isinstance(v, str) or v not in allowed for v in variants)
            or len(set(variants)) != len(variants)):
        raise ValueError("variants must list distinct native/raw_mix/translated_mix entries")
    polyp = run.task.name == "polyp"
    if polyp:
        for split in ("expert_train", "expert_val"):
            run.task.select(run.rows, target, split)
        if set(variants) & {"raw_mix", "translated_mix"}:
            run.task.select(run.rows, source, "expert_train")
    translator, provenance = (run.translation(source, target) if "translated_mix" in variants
                              else (None, None))

    frames, scores = {}, {}
    experts = {}
    for variant in variants:
        experts[variant] = run.train_expert(
            target, variant, donor_domain=source if variant != "native" else None,
            translator=translator if variant == "translated_mix" else None,
        )
    if polyp and {"raw_mix", "translated_mix"} <= experts.keys():
        batch_digests = []
        for variant in ("raw_mix", "translated_mix"):
            history_path = Path(experts[variant]["checkpoint"]).with_suffix(".validation.json")
            history = json.loads(history_path.read_text())
            batch_digests.append([epoch["batch_ids_sha256"] for epoch in history])
        if batch_digests[0] != batch_digests[1]:
            raise ValueError("B and C used different training frames or frame order")

    for variant, expert in experts.items():
        loaded = run.load_expert(expert, target, with_threshold=polyp)
        predict, threshold = loaded if polyp else (loaded, None)
        frames[variant], scores[variant] = run.evaluate(f"{target}_{variant}", predict, test, threshold=threshold)
        if polyp:
            scores[variant]["threshold"] = threshold
        del loaded
        del predict
    effects = {}
    for baseline, candidate in (("native", "raw_mix"), ("raw_mix", "translated_mix"),
                                ("native", "translated_mix")):
        if baseline in frames and candidate in frames:
            effects[f"{candidate}_minus_{baseline}"] = run.compare(frames[baseline], frames[candidate])
    return dict(protocol="training", target=target, seed=run.seed, scores=scores,
                effects=effects, translator=provenance)


def run(config_path, output=None, *, resume=None):
    return execute(config_path, "training", [evaluate_direction], output, resume=resume)
