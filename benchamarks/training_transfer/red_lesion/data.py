"""Prepare task-specific masks and assign the INESC Set 1 groups once."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from ...shared.manifest import audit_files, validate, write_manifest


ROLES = ("expert_train", "expert_val", "test")
FIELDS = ("sample_id", "group_id", "study_id", "dataset", "domain", "image",
          "mask", "anatomy", "split", "source_class", "source_ids", "procedure",
          "source_block", "group_quality", "positive", "foreground_pixels", "edge_px")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_file(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def mask_pixels(path, mode):
    with Image.open(path) as mask:
        channel = mask.getchannel("A") if mode == "alpha" else mask.convert("L")
        return np.asarray(channel) >= 128


def image_key(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest()


def example_panel(row, size=(320, 225), translated=None):
    with Image.open(row["mask"]) as file:
        mask = file.convert("L")
    with Image.open(translated or row["image"]) as file:
        image = file.convert("RGB")
    panel = Image.new("RGB", (size[0], size[1] + 30), "#202429")
    box = ImageOps.contain(image, size).size
    image = image.resize(box, Image.Resampling.BILINEAR)
    mask = mask.resize(box, Image.Resampling.NEAREST)
    boundary = np.asarray(mask, dtype=np.int16) - np.asarray(mask.filter(ImageFilter.MinFilter(3)))
    image.paste("#35f9da", mask=Image.fromarray(np.uint8(boundary)))
    panel.paste(image, ((size[0] - box[0]) // 2, (size[1] - box[1]) // 2))
    caption = f"{row['source_class']}  {row['sample_id'].split(':')[-1]}"
    ImageDraw.Draw(panel).text((7, size[1] + 6), caption, fill="white")
    return panel


def write_gallery(path, columns):
    width, height = (320, 255)
    canvas = Image.new("RGB", (width * len(columns), height * max(map(len, columns))), "#202429")
    for x, rows in enumerate(columns):
        for y, row in enumerate(rows):
            canvas.paste(example_panel(row), (x * width, y * height))
    canvas.save(path)


def save_row(output, pixels, **row):
    size, _ = image_key(Path(row["image"]))
    if pixels.shape[::-1] != size:
        raise ValueError(f"Image/mask geometry mismatch for {row['sample_id']}")
    mask_path = output / "masks" / (row["sample_id"].replace(":", "_") + ".png")
    Image.fromarray(pixels.astype(np.uint8) * 255).save(mask_path)
    y, x = np.where(pixels)
    return dict.fromkeys(FIELDS, "") | row | {
        "mask": str(mask_path), "positive": str(int(bool(x.size))),
        "foreground_pixels": str(x.size),
        "edge_px": str(min(x.min(), y.min(), size[0] - x.max() - 1, size[1] - y.max() - 1)) if x.size else "",
    }


def read_donors(root, output, excluded):
    candidates = defaultdict(list)
    for row in read_csv(root / "manifest.csv"):
        if (row["source_class"] in ("c01", "b01") and row["mask_quality"] == "precise"
                and row["modality"] == "conventional_endoscopy"):
            candidates[image_key(root / row["image"])].append(row)
    donors, examples = [], defaultdict(list)
    for rows in candidates.values():
        sources = "|".join(sorted(row["sample_id"] for row in rows))
        target_by_class = defaultdict(list)
        for row in rows:
            target = mask_pixels(root / row["mask"], "alpha" if row["source_class"] == "c01" else "gray")
            if not target.any() or target.all():
                raise ValueError(f"Invalid precise foreground in {row['sample_id']}")
            target_by_class[row["source_class"]].append((row, target))
        if len({r["study_id"] for r in rows}) != 1 or any(
            not np.array_equal(objects[0][1], target)
            for objects in target_by_class.values() for _, target in objects[1:]
        ):
            excluded.append({"domain": "classic", "source_ids": sources, "reason": "identical_frame_conflicting_annotation_or_study"})
            continue
        first = rows[0]
        stem = Path(first["image"]).stem
        common = dict(
            group_id=f"ers:{first['study_id']}", study_id=f"ers:{first['study_id']}",
            dataset="ers", domain="classic", image=str(root / first["image"]), split="expert_train",
            source_ids=sources, procedure=first["procedure"], group_quality="study",
        )
        for label, objects in target_by_class.items():
            native, target = objects[0]
            examples[label].append(save_row(output, target, **common, sample_id=f"ers-review:{native['sample_id']}",
                                            source_class=label))
        union = np.logical_or.reduce([objects[0][1] for objects in target_by_class.values()])
        donors.append(save_row(output, union, **common, sample_id=f"ers:{stem}",
                               source_class="|".join(sorted(target_by_class))))
    return donors, examples


def read_capsule(henry, root, output, excluded):
    groups = {r["sample_id"]: r for r in read_csv(henry / "split-manifest.csv") if r["dataset"] == "red-lesion-endoscopy"}
    candidates = defaultdict(list)
    with (henry / "merged-labels.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["source_type"] != "image" or row["dataset"] != "red-lesion-endoscopy":
                continue
            image = root / "A" / Path(row["file_path"]).name
            annotation_path = row["mask_path"] or row["annotation_path"]
            annotation = root / "B" / Path(annotation_path).name
            if not annotation_path or not annotation.is_file():
                excluded.append({"domain": "capsule", "source_ids": row["sample_id"], "reason": "missing_mask"})
                continue
            if hashlib.md5(image.read_bytes()).hexdigest() != row["image_md5"]:
                raise ValueError(f"INESC image differs from Henry's snapshot: {image}")
            candidates[image_key(image)].append((row, image, annotation))
    if len(groups) != sum(map(len, candidates.values())) + sum(r["domain"] == "capsule" for r in excluded):
        raise ValueError("Henry's Red Lesion tables disagree")

    frames = []
    for copies in candidates.values():
        target = mask_pixels(copies[0][2], "gray")
        sources = "|".join(sorted(row["sample_id"] for row, _, _ in copies))
        if any(not np.array_equal(target, mask_pixels(mask, "gray")) for _, _, mask in copies[1:]):
            excluded.append({"domain": "capsule", "source_ids": sources, "reason": "identical_frame_conflicting_masks"})
            continue
        first, image, _ = copies[0]
        assigned = groups[first["sample_id"]]
        if any(groups[r["sample_id"]]["group_id"] != assigned["group_id"] for r, _, _ in copies):
            raise ValueError(f"Identical capsule frame spans groups: {sources}")
        if (first["is_negative"] == "True") == bool(target.any()):
            raise ValueError(f"Unexpected capsule mask polarity: {image}")
        frames.append(save_row(output, target, sample_id=first["sample_id"], source_ids=sources,
                               group_id=assigned["group_id"], study_id=assigned["study_id"],
                               dataset=first["dataset"], domain="capsule", image=str(image),
                               source_class=first["finding_raw"], procedure=first["procedure"],
                               group_quality=assigned["group_quality"],
                               source_block=json.loads(first["extra_json"])["source_block"]))
    return frames


def assign_capsule(frames, seed):
    grouped = defaultdict(list)
    for row in frames:
        grouped[row["group_id"]].append(row)
    group_ids = sorted(grouped)
    counts = np.asarray([
        [sum(row["positive"] == str(cls) and (not mixed or row["source_block"] == "png320")
             for row in grouped[group]) for mixed in (False, True) for cls in (0, 1)]
        for group in group_ids
    ])
    n = len(group_ids)
    holdout = max(2, round(n * .15))
    cuts = (holdout, holdout * 2)
    targets = np.asarray((.15, .15, .70))[:, None]
    totals = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    winner, best = None, float("inf")
    for _ in range(12000):
        groups = np.split(rng.permutation(n), cuts)
        if any(((counts[group, :2] > 0).sum(axis=0) < 2).any()
               or (counts[group, 2:].sum(axis=0) == 0).any() for group in groups):
            continue
        actual = np.asarray([counts[group].sum(axis=0) for group in groups])
        score = float(((actual / totals - targets) ** 2 / targets).sum())
        if score < best:
            winner, best = groups, score
    if winner is None:
        raise ValueError("No INESC split with positive and negative group and png320 coverage")
    for role, indices in zip(("expert_val", "test", "expert_train"), winner):
        for i in indices:
            for row in grouped[group_ids[i]]:
                row["split"] = role


def decoder_exposure(checkpoint, selection, exposure):
    import torch

    provenance = json.loads(selection.read_text())
    source = next((path for path in exposure if sha256(path) == provenance["source_splits_sha256"]), None)
    if source is None:
        raise ValueError("The decoder selection source does not match an audited split")
    splits = json.loads(source.read_text())["splits"]
    paths = set(provenance["selected_paths"])
    roles = {"train": [row for row in splits["train"] if row["path"] in paths],
             "validation": splits["validation"]}
    selected_digest = hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if selected_digest != state["training"]["selection_digest"]:
        raise ValueError("Recovered decoder frame list does not match its saved digest")
    return roles, {"checkpoint_sha256": sha256(checkpoint), "selected_stages_sha256": selected_digest,
                   "selection": str(selection), "source": str(source)}


def audit_overlap(frames, henry, exposure, decoder_checkpoint=None, decoder_selection=None):
    test = {}
    for row in frames:
        if row["split"] == "test":
            file = Path(row["image"])
            with Image.open(file) as image:
                rgb = image.convert("RGB")
                pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            test[file.name] = (sha256(file), pixel_hash)
    test_stems = {Path(name).stem for name in test}
    fit_bytes, fit_pixels = set(), set()
    direct = set()
    unresolved = set()
    stages = {}
    for manifest in exposure:
        payload = json.loads(manifest.read_text())
        roles = {role: records for role, records in payload["splits"].items()
                 if role in ("train", "validation", "val", "posttrain")}
        if not roles:
            raise ValueError(f"No fitting or selection roles found in {manifest}")
        stages[str(manifest)] = (roles, {"sha256": sha256(manifest)})
    if decoder_checkpoint:
        stages[str(decoder_checkpoint)] = decoder_exposure(decoder_checkpoint, decoder_selection, exposure)
    reports = {}
    for path, (roles, details) in stages.items():
        for records in roles.values():
            for record in records:
                file = Path(record["path"])
                if file.name in test:
                    direct.add(file.name)
                fit_bytes.add(record.get("file_sha256"))
                fit_pixels.add(record.get("pixel_sha256"))
                if not record.get("pixel_sha256") or not record.get("file_sha256"):
                    unresolved.add(str(file))
        reports[path] = details | {"roles": {role: len(rows) for role, rows in roles.items()}}
    exact = sorted(direct | {name for name, (binary, pixels) in test.items()
                             if binary in fit_bytes or pixels in fit_pixels})
    linked = []
    for row in read_csv(henry / "near-dup-pairs.csv"):
        for a, b in (("a", "b"), ("b", "a")):
            if (row[f"dataset_{a}"] == "red-lesion-endoscopy"
                    and row[f"sample_{a}"].split(":")[-1] in test_stems
                    and row[f"dataset_{b}"] in ("kvasir-capsule", "hyper-kvasir")):
                linked.append(row)
    if exact or any(row["linked"].lower() == "true" for row in linked):
        raise ValueError(f"Translator exposure overlaps INESC test: {exact or linked}")
    return {"manifests": reports, "test_frames": len(test), "exact_overlaps": exact,
            "near_duplicate_candidates_in_henry": linked, "unresolved_paths": sorted(unresolved),
            "scope": "Listed stages only. Henry's similarity search was within imaging domains. Pretraining without sample lists is unverified."}


def prepare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "masks").mkdir()
    excluded = []
    donors, examples = read_donors(args.ers.resolve(), output, excluded)
    capsule = read_capsule(args.henry.resolve(), args.inesc.resolve(), output, excluded)
    assign_capsule(capsule, args.seed)
    rows = sorted(donors + capsule, key=lambda row: row["sample_id"])
    validate(rows)
    audit_files(rows)
    write_manifest(output / "candidates.csv", rows)
    write_csv(output / "excluded.csv", excluded, ("domain", "source_ids", "reason"))
    write_gallery(output / "source_masks.png", [
        representative(examples["c01"], 6), representative(examples["b01"], 6),
        representative([r for r in capsule if r["split"] == "expert_train" and r["positive"] == "1"], 6),
    ])
    json_file(output / "audit.json", {
        "seed": args.seed, "manifest_sha256": sha256(output / "candidates.csv"),
        "capsule": summarize(capsule), "ers": summarize(donors),
        "excluded": dict(Counter(r["reason"] for r in excluded)),
        "overlap": audit_overlap(capsule, args.henry, args.exposure,
                                 args.decoder_checkpoint, args.decoder_selection),
        "capsule_grouping": "Henry's proxy blocks linked by duplicates. Patient and recording identities unavailable.",
    })


def representative(rows, count):
    ranked = sorted(rows, key=lambda r: int(r["foreground_pixels"]))
    if len(ranked) <= count:
        return ranked
    return [ranked[i] for i in np.linspace(0, len(ranked) - 1, count, dtype=int)]


def summarize(rows):
    report = {}
    for split in sorted({r["split"] for r in rows}):
        subset = [r for r in rows if r["split"] == split]
        report[split] = {
            "frames": len(subset), "groups": len({r["group_id"] for r in subset}),
            "positive_groups": len({r["group_id"] for r in subset if r["positive"] == "1"}),
            "negative_groups": len({r["group_id"] for r in subset if r["positive"] == "0"}),
            "frames_by_class": dict(Counter(r["source_class"] for r in subset)),
            "frames_by_block_and_mask": dict(Counter(f"{r['source_block']}/{r['positive']}" for r in subset
                                                        if r["source_block"])),
        }
    return report
