"""Evaluate one source-domain expert on paired raw and translated target frames."""

from ..shared.experiment import execute
from ..shared.training import set_seed


def evaluate_direction(run, source, target, test):
    panel_limit = int(run.config.get("panel_limit", 0))
    if panel_limit < 0:
        raise ValueError("panel_limit must be nonnegative")
    expert = run.config.get("experts", {}).get(source) or run.train_expert(source)
    if expert.get("kind") == "polyp_pvt":
        from .polyp_pvt import PolypPVT

        if run.task.name != "segmentation":
            raise ValueError("Polyp-PVT requires a segmentation task")
        model = PolypPVT(run.base / expert["checkpoint"], run.base / expert["implementation_root"], run.device)
        predict = model.predict
        expert_provenance = "unverified_external"
    else:
        predict = run.load_expert(expert, source, source_only=True)
        expert_provenance = "native_expert_same_manifest"

    translator, provenance = run.translation(target, source)
    home_score = None
    label_column = "mask" if run.task.name == "segmentation" else "anatomy"
    if any(r["domain"] == source and r["split"] == "test" and r[label_column] for r in run.rows):
        home = run.task.select(run.rows, source, "test")
        _, home_score = run.evaluate(f"frozen_{source}_home", predict, home)

    direct, raw_score = run.evaluate(f"frozen_{target}_raw", predict, test, panel_limit=panel_limit)
    set_seed(run.seed)
    adapted, adapted_score = run.evaluate(f"frozen_{target}_translated", predict, test, translator, panel_limit)
    return dict(protocol="frozen", target=target, expert_domain=source, seed=run.seed,
                expert=expert, translator=provenance, expert_provenance=expert_provenance,
                scores=dict(home=home_score, raw=raw_score, translated=adapted_score),
                effects=run.compare(direct, adapted))


def run(config_path, output=None):
    return execute(config_path, "frozen", [evaluate_direction], output)
