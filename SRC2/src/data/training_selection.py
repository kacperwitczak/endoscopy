"""Read a fixed, train-only selection without regenerating datasets."""

import json

from src.utils.config import PROJECT_ROOT
from src.utils.files import file_hash


def apply_train_selection(records, config):
    selection_info = None
    if config.get("train_selection"):
        settings = config["train_selection"]
        selection_path = (PROJECT_ROOT / settings["path"]).resolve()
        if not selection_path.is_relative_to(
            (PROJECT_ROOT / "data/protocol").resolve()
        ):
            raise ValueError("Train selection must stay in data/protocol")
        if not selection_path.is_file():
            raise FileNotFoundError(
                "Prepare selection once with prepare_data.py --action diversity --config <experiment.yaml>"
            )
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if (
            selection.get("format") != "diverse_reconstruction_train_v1"
            or selection.get("source_splits_sha256")
            != file_hash(PROJECT_ROOT / config["splits"])
            or selection.get("settings") != settings
        ):
            raise ValueError("Train selection settings or source split differ")
        paths = selection["selected_paths"]
        keep = set(paths)
        train_paths = {r["path"] for r in records}
        if len(paths) != len(keep) or not keep or not keep <= train_paths:
            raise ValueError("Selection contains duplicate or non-training paths")
        required = {
            r["path"]
            for r in records
            if r["domain"] != "CE" or r.get("label") not in settings["caps"]
        }
        if not required <= keep:
            raise ValueError("Selection must retain uncapped classes and ENDO")
        records = [r for r in records if r["path"] in keep]
        for label, cap in settings["caps"].items():
            if (
                not 1
                <= sum(r["domain"] == "CE" and r.get("label") == label for r in records)
                <= cap
            ):
                raise ValueError("Selection exceeds configured class cap")
        selection_info = {
            "path": str(selection_path),
            "sha256": file_hash(selection_path),
            "class_counts": selection["class_counts"],
        }
    return records, selection_info
