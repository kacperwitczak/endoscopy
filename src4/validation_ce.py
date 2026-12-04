"""Render a fixed set of real capsule validation frames before and after restoration."""

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from benchamarks.shared.experiment import write_json
from benchamarks.shared.manifest import read_manifest
from benchamarks.shared.tasks import read_image

from .config import build_model
from .data import normalize_image, representative_frames, seed_for
from .inference import checked_restore, read_checkpoint
from .paths import output_path, sha256


@dataclass(frozen=True)
class CapsulePreview:
    images: torch.Tensor
    labels: tuple[str, ...] = ()


def capsule_class(row):
    return Path(row["image"]).parent.name


def select_capsule_by_class(rows, per_class, seed):
    classes = defaultdict(list)
    for row in rows:
        if row["domain"] == "capsule" and row["split"] != "test":
            classes[capsule_class(row)].append(row)
    return [
        row for label, frames in sorted(classes.items())
        for row in representative_frames(frames, per_class, seed_for(seed, label))
    ]


def prepare_capsule_preview(rows, config, destination, *, count=None, per_class=None):
    data = config["data"]
    training = config["training"]
    if count is None and per_class is None:
        per_class = training.get("capsule_frames_per_class")
    if count is None:
        count = training.get("capsule_sample_count", training["sample_count"])
    if per_class is not None:
        selected = select_capsule_by_class(rows, per_class, data["seed"])
    else:
        candidates = [
            row for row in rows
            if row["domain"] == "capsule" and row["split"] in ("translator_val", "expert_val")
        ]
        selected = representative_frames(candidates, count, data["seed"]) if count else []
    if not selected:
        return None
    labels = tuple(map(capsule_class, selected)) if per_class is not None else ()
    records = [{key: row[key] for key in ("sample_id", "group_id", "dataset", "split")} for row in selected]
    for record, label in zip(records, labels):
        record["class"] = label
    write_json(destination / "validation_ce_frames.json", records)
    resize_mode = data.get("resize_mode", "letterbox")
    images = torch.cat([normalize_image(read_image(row), data["image_size"], resize_mode=resize_mode)[0]
                        for row in selected])
    return CapsulePreview(images, labels)


def render_class_panel(comparisons, labels, headers):
    groups = []
    for label, indices in groupby(range(len(labels)), key=labels.__getitem__):
        frames = comparisons[list(indices)]
        grid = make_grid(frames.flatten(0, 1), nrow=2 * len(headers), padding=4, pad_value=0.07)
        groups.append((label, to_pil_image(grid)))
    gutter, header_height, gap = 150, 22, 4
    width = max(grid.width for _, grid in groups)
    height = sum(grid.height + gap for _, grid in groups)
    panel = Image.new("RGB", (gutter + width, header_height + height), (18, 18, 18))
    draw = ImageDraw.Draw(panel)
    column_width = comparisons.shape[-1] + 4
    for index, heading in enumerate(headers * 2):
        x = gutter + 4 + index * column_width
        if x < panel.width:
            draw.text((x, 4), heading, fill="white")
    top = header_height
    for label, grid in groups:
        panel.paste(grid, (gutter, top))
        draw.text((8, top + 8), label, fill="white")
        top += grid.height + gap
    return panel


@torch.inference_mode()
def save_capsule_preview(model, preview, config, device, destination, epoch):
    if preview is None:
        return
    model.eval()
    inputs = preview.images
    steps = config["sampling"]["steps"]
    seed = config["data"]["seed"]
    strengths = config["sampling"].get("capsule_preview_strengths", [None])
    columns = [inputs]
    headers = ["Klatka CE"]
    for strength in strengths:
        options = {} if strength is None else {"img2img_strength": strength}
        headers.append("Wynik CE -> ENDO" if strength is None else f"Szum {strength:.2f} / DDIM {steps}")
        columns.append(torch.cat([
            checked_restore(model, frame.to(device), steps, seed_for(seed, f"capsule-preview:{index}"),
                            **options).cpu()
            for index, frame in enumerate(inputs.split(1))
        ]))
    comparisons = torch.stack(columns, dim=1).add(1).mul(0.5)
    if preview.labels:
        panel = render_class_panel(comparisons, preview.labels, headers)
    else:
        rows_per_column = (len(comparisons) + 1) // 2 if len(comparisons) > 6 else len(comparisons)
        grids = [
            to_pil_image(make_grid(column.flatten(0, 1), nrow=len(headers), padding=4, pad_value=0.07))
            for column in comparisons.split(rows_per_column)
        ]
        panel = Image.new("RGB", (sum(grid.width for grid in grids), grids[0].height + 22), (18, 18, 18))
        draw = ImageDraw.Draw(panel)
        left = 0
        for grid in grids:
            panel.paste(grid, (left, 22))
            for index, label in enumerate(headers):
                draw.text((left + 4 + index * (inputs.shape[-1] + 4), 4), label, fill="white")
            left += grid.width
    path = destination / f"validation_ce_{epoch:04d}.png"
    temporary = path.with_suffix(".tmp")
    panel.save(temporary, format="PNG")
    temporary.replace(path)


def preview_checkpoints(run, *, follow, checkpoint="latest", count=None, per_class=None,
                        device="cpu", through_epoch=None):
    """Render selected checkpoints in the run directory or an additional gallery."""
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = Path(config["data"]["manifest"])
    manifest_hash = sha256(manifest)
    destination = run
    if per_class is not None:
        destination = run / f"validation_ce_{per_class}_per_class"
    elif count is not None:
        destination = run / f"validation_ce_{count}_frames"
    if destination != run:
        destination.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    preview = prepare_capsule_preview(read_manifest(manifest), config, destination,
                                      count=count, per_class=per_class)
    if preview is None:
        print("No capsule validation frames selected.", flush=True)
        return
    device = torch.device(device)
    final_epoch = config["training"]["epochs"] if through_epoch is None else through_epoch
    print(f"Selected {len(preview.images)} capsule preview frames in {destination}", flush=True)
    model = None
    checkpoint_path = run / f"{checkpoint}.pt"
    observed = None
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if checkpoint_path.is_file() and (modified := checkpoint_path.stat().st_mtime_ns) != observed:
            state = read_checkpoint(checkpoint_path)
            if state["manifest_sha256"] != manifest_hash or any(
                state["config"][key] != config[key] for key in ("method", "model", "data", "sampling")
            ):
                raise ValueError("Run configuration or dataset differs from the checkpoint")
            epoch = state["epoch"]
            path = destination / f"validation_ce_{epoch:04d}.png"
            if not path.is_file():
                if model is None:
                    model = build_model(state["config"], device)
                    if getattr(model, "foundation_provenance", None) != state.get("foundation_provenance"):
                        raise ValueError("Frozen foundation differs from the checkpoint")
                model.load_state_dict(state["model"])
                save_capsule_preview(model, preview, config, device, destination, epoch)
                print(path, flush=True)
            del state
            if not follow or epoch >= final_epoch:
                return
            observed = modified
            deadline = time.monotonic() + 900
        elif not follow:
            raise FileNotFoundError(f"No completed checkpoint: {checkpoint_path}")
        time.sleep(5)
    raise TimeoutError(f"No new checkpoint for 15 minutes: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training output directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--follow", action="store_true", help="Watch for new completed checkpoints")
    source.add_argument("--best", action="store_true", help="Render the best checkpoint")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frames", type=int, help="Render this many frames in a separate gallery")
    selection.add_argument("--per-class", type=int, help="Render up to this many CE frames per class in a separate gallery")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--through-epoch", type=int, help="Stop following after rendering this epoch")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.frames, args.per_class, args.through_epoch)):
        parser.error("Frame limits and epoch numbers must be positive")
    preview_checkpoints(
        output_path(args.run), follow=args.follow,
        checkpoint="best" if args.best else "latest", count=args.frames, per_class=args.per_class,
        device=args.device, through_epoch=args.through_epoch,
    )


if __name__ == "__main__":
    main()
