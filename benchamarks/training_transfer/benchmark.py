"""Compare native, raw donor and translated donor training on an original target test."""

from ..shared.experiment import execute


def evaluate_direction(run, source, target, test):
    variants = run.config.get("variants", ["native", "raw_mix", "translated_mix"])
    allowed = {"native", "raw_mix", "translated_mix"}
    if (not isinstance(variants, list) or not variants
            or any(not isinstance(v, str) or v not in allowed for v in variants)
            or len(set(variants)) != len(variants)):
        raise ValueError("variants must list distinct native/raw_mix/translated_mix entries")
    translator, provenance = (run.translation(source, target) if "translated_mix" in variants
                              else (None, None))

    frames, scores = {}, {}
    experts = {}
    for variant in variants:
        experts[variant] = run.train_expert(
            target, variant, donor_domain=source if variant != "native" else None,
            translator=translator if variant == "translated_mix" else None,
        )
    for variant, expert in experts.items():
        predict = run.load_expert(expert, target)
        frames[variant], scores[variant] = run.evaluate(f"{target}_{variant}", predict, test)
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
