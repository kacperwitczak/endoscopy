"""Use the existing transfer runner and assemble the pilot's paired report."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import yaml

from ...shared.manifest import read_manifest, write_manifest
from ..benchmark import run as train_transfer
from .data import sha256, write_csv


VARIANTS = {"A": "native", "B": "raw_mix", "C": "translated_mix"}
EFFECTS = {"C-B": "translated_mix_minus_raw_mix", "B-A": "raw_mix_minus_native",
           "C-A": "translated_mix_minus_native"}


def smoke_manifest(rows, path):
    val = [r for r in rows if r["domain"] == "capsule" and r["split"] == "expert_val"]
    groups = sorted({r["group_id"] for r in val})
    heldout = []
    for group in groups:
        rest = [r for r in val if r["group_id"] != group]
        selected = [r for r in val if r["group_id"] == group]
        if {r["positive"] for r in rest} == {"0", "1"} and {r["positive"] for r in selected} == {"0", "1"}:
            heldout = [group]
            break
    if not heldout:
        for positive in ("0", "1"):
            choices = sorted({r["group_id"] for r in val if r["positive"] == positive} - set(heldout))
            heldout.append(choices[0])
    subset = [r for r in rows if r["split"] == "expert_train"]
    for role, eligible in (
        ("test", [r for r in val if r["group_id"] in heldout]),
        ("expert_val", [r for r in val if r["group_id"] not in heldout]),
    ):
        for cls in ("0", "1"):
            candidates = [r for r in eligible if r["positive"] == cls]
            if not candidates:
                raise ValueError(f"No {cls} frames for smoke {role}")
            subset.extend(dict(row, split=role) for row in candidates[:4])
    write_manifest(path, subset)


def rate(frames):
    values = [frame["scores"]["negative_frame_alarm"] for frame in frames
              if frame["scores"]["negative_frame_alarm"] is not None]
    return mean(values) if values else None


def report(path):
    rows = []
    columns = ("seed", "comparison", "dice", "dice_ci95_low", "dice_ci95_high",
               "false_alarm_rate_per_frame", "false_alarm_rate_group_weighted")
    results = json.loads((path / "results.json").read_text())["results"]
    values_by_comparison = defaultdict(list)
    for result in results:
        seed = result["seed"]
        folder = path / f"seed_{seed}"
        batch_traces = []
        alarms = {}
        for tag, variant in VARIANTS.items():
            prefix = folder / f"capsule_{variant}"
            frames = json.loads(prefix.with_suffix(".json").read_text())
            scores = result["scores"][variant]
            alarms[tag] = rate(frames)
            rows.append(dict(seed=seed, comparison=tag, dice=scores["dice"],
                             false_alarm_rate_per_frame=alarms[tag],
                             false_alarm_rate_group_weighted=scores["negative_frame_alarm"]))
            if tag in ("B", "C"):
                history = json.loads(prefix.with_suffix(".validation.json").read_text())
                batch_traces.append([epoch["batch_ids_sha256"] for epoch in history])
        if batch_traces[0] != batch_traces[1]:
            raise ValueError(f"B/C batch IDs differed for seed {seed}")
        for key, name in EFFECTS.items():
            effect = result["effects"][name]
            high, low = key.split("-")
            bounds = effect["ci95"] or (None, None)
            rows.append(dict(seed=seed, comparison=key, dice=effect["delta"]["dice"],
                             dice_ci95_low=bounds[0], dice_ci95_high=bounds[1],
                             false_alarm_rate_per_frame=alarms[high] - alarms[low],
                             false_alarm_rate_group_weighted=effect["delta"]["negative_frame_alarm"]))
    for row in rows:
        values_by_comparison[row["comparison"]].append(row)
    for comparison, records in values_by_comparison.items():
        rows.append(dict(seed="mean", comparison=comparison, **{
            key: mean(row[key] for row in records)
            for key in ("dice", "false_alarm_rate_per_frame", "false_alarm_rate_group_weighted")
        }))
    write_csv(path / "abc.csv", rows, columns)


def run(args):
    config = yaml.safe_load(args.config.read_text())
    manifest = args.manifest.resolve()
    cache = args.cache.resolve()
    review = json.loads(manifest.with_suffix(".review.json").read_text())
    if review["manifest_sha256"] != sha256(manifest) or review["mapping_sha256"] != sha256(cache):
        raise ValueError("Final manifest or translation cache changed after review")
    if review["checkpoint_sha256"] != config["translator"]["options"]["checkpoint_sha256"]:
        raise ValueError("Reviewed translation was generated with different weights")
    for file, digest in review["included_translations"].items():
        if sha256(cache.parent / file) != digest:
            raise ValueError(f"Reviewed translation changed: {file}")
    rows = read_manifest(manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        manifest = output / "smoke_manifest.csv"
        smoke_manifest(rows, manifest)
        config["seeds"] = config["seeds"][:1]
        config["training"].update(epochs=1, steps_per_epoch=2)
        config["limitations"].append("Smoke run uses two updates and subsets of expert_val; the locked test is unused.")
    config["manifest"] = str(manifest)
    config["device"] = args.device or config["device"]
    config["donor_review"] = review
    config["translator"]["options"]["mapping"] = str(cache)
    torch.set_num_threads(args.threads)
    path = output / "effective.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    result = train_transfer(path, output)
    report(result)
    print(f"A/B/C results: {result / 'abc.csv'}")
