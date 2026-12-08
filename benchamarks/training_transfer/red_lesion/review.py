"""Check restored CycleDiff geometry and record one shared donor decision."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

from ...shared.manifest import audit_files, read_manifest, write_manifest
from ...shared.tasks import read_image
from ..adapters.cached import build_translator
from .data import example_panel, json_file, mask_pixels, read_csv, sha256, write_csv


REVIEW_FIELDS = ("sample_id", "source_class", "source_ids", "foreground_pixels", "edge_px",
                 "pixels_outside_field", "geometry_issue", "translation_sha256", "panel",
                 "decision", "reason")


def donor_rows(rows):
    return [r for r in rows if r["domain"] == "classic" and r["split"] == "expert_train"]


def read_cache(manifest, cache):
    rows = read_manifest(manifest)
    mapping = json.loads(cache.read_text())
    contract = json.loads((cache.parent / "contract.json").read_text())
    records = {r["sample_id"]: r for r in mapping["records"]}
    if (contract["manifest_sha256"] != sha256(manifest)
            or contract["checkpoint_sha256"] != mapping["checkpoint_sha256"]
            or contract["direction"] != mapping["direction"]
            or contract["steps"] != mapping["steps"]
            or contract.get("inference_batch_size", 1) != mapping.get("inference_batch_size", 1)
            or mapping["direction"] != "ENDO_TO_CE"
            or not mapping["complete"]
            or len(records) != len(mapping["records"])
            or set(records) != {r["sample_id"] for r in donor_rows(rows)}):
        raise ValueError("Translation cache does not match the candidate manifest")
    return rows, mapping, records


def geometry_check(mask, geometry):
    h, w = mask.shape
    left, top, right, bottom = geometry["field_bbox"]
    right, bottom = min(right, w), min(bottom, h)
    if left < 0 or top < 0 or right <= left or bottom <= top:
        raise ValueError(f"Invalid field bounds for mask geometry: {geometry}")
    field = mask[top:bottom, left:right]
    lost = int(mask.sum() - field.sum())
    if geometry.get("flip") or tuple(geometry["crop"]) != (0, 0, right - left, bottom - top):
        return lost, "unsupported_additional_geometry"
    if lost:
        return lost, "foreground_clipped_by_translator"
    projected = Image.fromarray(field.astype(np.uint8)).resize(tuple(geometry["resized"]), Image.Resampling.NEAREST)
    if not np.asarray(projected).any():
        return lost, "foreground_disappears_at_translation_resolution"
    return lost, ""


def review(args):
    cache = args.cache.resolve()
    rows, mapping, records = read_cache(args.manifest, cache)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "panels").mkdir()
    (args.output / "restored").mkdir()
    torch.set_num_threads(2)
    restore = build_translator(source="classic", destination="capsule", reference=[], device=torch.device("cpu"),
                               config_dir=cache.parent, options={"mapping": cache.name,
                                                                  "checkpoint_sha256": mapping["checkpoint_sha256"]})
    table, panels = [], []
    donors = sorted(donor_rows(rows), key=lambda r: (int(r["edge_px"]), int(r["foreground_pixels"])))
    for row in donors:
        record = records[row["sample_id"]]
        lost, issue = geometry_check(mask_pixels(Path(row["mask"]), "gray"), record["geometry"])
        stem = row["sample_id"].replace(":", "_")
        restored = args.output / "restored" / f"{stem}.png"
        to_pil_image(restore(read_image(row))[0]).save(restored)
        pair = Image.new("RGB", (880, 375), "#202429")
        for i, (title, path) in enumerate((("ERS original", None), ("CycleDiff in original coordinates", restored))):
            ImageDraw.Draw(pair).text((i * 440 + 8, 6), title, fill="white")
            pair.paste(example_panel(row, (440, 320), path), (i * 440, 23))
        panel = f"panels/{stem}.png"
        pair.save(args.output / panel)
        if len(panels) < 8:
            panels.append(pair)
        table.append({k: row[k] for k in REVIEW_FIELDS[:5]} | {
            "pixels_outside_field": lost, "geometry_issue": issue,
            "translation_sha256": sha256(cache.parent / record["file"]),
            "panel": panel, "decision": "exclude" if issue else "pending", "reason": issue,
        })
    collage = Image.new("RGB", (880, 375 * len(panels)), "#202429")
    for i, panel in enumerate(panels):
        collage.paste(panel, (0, 375 * i))
    collage.save(args.output / "translation_masks.png")
    write_csv(args.output / "decisions.csv", table, REVIEW_FIELDS)


def shortlist(args):
    rows = read_manifest(args.manifest)
    available = {r["sample_id"] for r in donor_rows(rows)}
    if set(args.donor) - available:
        raise ValueError(f"Unknown donor IDs: {sorted(set(args.donor) - available)}")
    write_manifest(args.output, [r for r in rows if r["domain"] == "capsule" or r["sample_id"] in args.donor])


def finalize(args):
    rows, mapping, records = read_cache(args.manifest, args.cache)
    decisions = read_csv(args.decisions)
    by_id = {r["sample_id"]: r for r in decisions}
    if len(by_id) != len(decisions) or set(by_id) != set(records):
        raise ValueError("The review must contain exactly one decision per donor")
    for row in donor_rows(rows):
        sample = row["sample_id"]
        decision = by_id[sample]
        record = records[sample]
        _, issue = geometry_check(mask_pixels(Path(row["mask"]), "gray"), record["geometry"])
        if (decision["decision"] not in ("include", "exclude") or not decision["reason"].strip()
                or decision["translation_sha256"] != sha256(args.cache.parent / record["file"])
                or (decision["decision"] == "include" and issue)):
            raise ValueError(f"Unresolved or invalid review decision for {sample}")
    included = {sample for sample, row in by_id.items() if row["decision"] == "include"}
    if not included:
        raise ValueError("No compatible, registered donors were approved")
    final = [r for r in rows if r["domain"] == "capsule" or r["sample_id"] in included]
    audit_files(final)
    write_manifest(args.output, final)
    json_file(args.output.with_suffix(".review.json"), {
        "manifest_sha256": sha256(args.output), "candidates_sha256": sha256(args.manifest),
        "mapping_sha256": sha256(args.cache), "checkpoint_sha256": mapping["checkpoint_sha256"],
        "decisions_sha256": sha256(args.decisions), "included_donors": len(included),
        "included_translations": {records[sample]["file"]: by_id[sample]["translation_sha256"]
                                  for sample in sorted(included)},
        "excluded_donors": [r for r in decisions if r["decision"] == "exclude"],
    })
