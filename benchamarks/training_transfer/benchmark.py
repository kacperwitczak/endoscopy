"""Compare native, raw donor and translated donor training on an original target test."""

from ..shared.experiment import execute


def evaluate_direction(run, source, target, test):
    native = run.train_expert(target)
    raw_mix = run.train_expert(target, "raw_mix", donor_domain=source)
    translator, provenance = run.translation(source, target)
    translated_mix = run.train_expert(target, "translated_mix", donor_domain=source, translator=translator)

    frames, scores = {}, {}
    for variant, expert in (("native", native), ("raw_mix", raw_mix), ("translated_mix", translated_mix)):
        predict = run.load_expert(expert, target)
        frames[variant], scores[variant] = run.evaluate(f"{target}_{variant}", predict, test)
        del predict
    effects = {
        "raw_mix_minus_native": run.compare(frames["native"], frames["raw_mix"]),
        "translated_mix_minus_raw_mix": run.compare(frames["raw_mix"], frames["translated_mix"]),
        "translated_mix_minus_native": run.compare(frames["native"], frames["translated_mix"]),
    }
    return dict(protocol="training", target=target, seed=run.seed, scores=scores,
                effects=effects, translator=provenance)


def run(config_path, output=None):
    return execute(config_path, "training", [evaluate_direction], output)
