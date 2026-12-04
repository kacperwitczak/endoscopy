"""Run the archived June ControlNet training recipe with output under SRC4."""

import argparse
import json
import time
from pathlib import Path
from zipfile import is_zipfile

from src.endo_diffusion_translate.config import (
    DataConfig,
    DiffusionConfig,
    ExperimentConfig,
    SyntheticDegradationConfig,
    TrainConfig,
)
from src.endo_diffusion_translate.train_control import train
from src.endo_translate.utils import list_images

from .paths import REPO, SRC4, output_path


REFERENCE_CONFIG = REPO / "runs/endo_diffusion_translate/control/20260607_031140/config.json"
OUTPUT = SRC4 / "outputs/training_unet_june_reproduction"
EPOCHS = 3
REFERENCE_STEPS = 17_712


def reproduction_config(output, device):
    saved = json.loads(REFERENCE_CONFIG.read_text(encoding="utf-8"))
    data = DataConfig(**{
        **saved["data"],
        "capsule_root": Path(saved["data"]["capsule_root"]),
        "classical_root": Path(saved["data"]["classical_root"]),
    })
    training = TrainConfig(**{
        **saved["train"],
        "output_dir": output_path(output),
        "epochs": EPOCHS,
        "resume": None,
        "device": device,
    })
    return ExperimentConfig(
        data=data,
        diffusion=DiffusionConfig(**saved["diffusion"]),
        train=training,
        synthetic_degradation=SyntheticDegradationConfig(**saved["synthetic_degradation"]),
    )


def preview_reproduction(run, device):
    import torch

    from benchamarks.shared.manifest import read_manifest

    from .models.pixel import PairedUNet
    from .validation_ce import prepare_capsule_preview, save_capsule_preview

    torch.set_num_threads(2)
    saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
    preview_config = {
        "data": {"seed": saved["train"]["seed"], "image_size": saved["data"]["image_size"],
                 "resize_mode": "square_bicubic"},
        "training": {"sample_count": 0, "capsule_frames_per_class": 2},
        "sampling": {"steps": 40, "capsule_preview_strengths": [0.45, 0.65]},
    }
    gallery = run / "validation_ce_2_per_class"
    gallery.mkdir(exist_ok=True)
    rows = read_manifest(SRC4 / "data/splits_hyperkvasir_90_10.csv")
    preview = prepare_capsule_preview(rows, preview_config, gallery)
    if preview is None:
        raise ValueError("No CE frames available for the reproduction gallery")
    print(f"Selected {len(preview.images)} capsule frames in {gallery}", flush=True)

    device = torch.device(device)
    model = PairedUNet(**{key: value for key, value in saved["diffusion"].items() if key != "sample_steps"})
    model.to(device)
    for epoch in range(1, saved["train"]["epochs"] + 1):
        checkpoint = run / "checkpoints" / f"epoch_{epoch:04d}.pt"
        deadline = time.monotonic() + 3600
        # The old writer saves directly to this path. Wait for the complete ZIP archive.
        while not is_zipfile(checkpoint):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Checkpoint did not finish writing: {checkpoint}")
            time.sleep(5)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["epoch"] != epoch or state["step"] != epoch * (REFERENCE_STEPS // EPOCHS):
            raise ValueError(f"Unexpected epoch or training step in {checkpoint}")
        model.denoiser.load_state_dict(state["denoiser"], strict=True)
        del state
        save_capsule_preview(model, preview, preview_config, device, gallery, epoch)
        print(gallery / f"validation_ce_{epoch:04d}.png", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUTPUT)
    mode.add_argument("--preview-run", type=Path, help="Render class-balanced CE panels from a reproduction run")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.preview_run is not None:
        from src.endo_translate.utils import resolve_device

        preview_reproduction(output_path(args.preview_run), resolve_device(args.device))
        return
    cfg = reproduction_config(args.output, args.device)
    capsule_count = len(list_images(cfg.data.capsule_root, cfg.data.source_classes))
    endo_count = len(list_images(
        cfg.data.classical_root, cfg.data.target_classes, cfg.data.target_exclude_classes
    ))
    batches = max(capsule_count, endo_count) // cfg.data.batch_size
    if not endo_count or batches * cfg.train.epochs != REFERENCE_STEPS:
        parser.error(f"Expected {REFERENCE_STEPS} batches from the June data, found {batches * cfg.train.epochs}")
    print(f"June reproduction: {endo_count} original ENDO frames, {capsule_count} CE frames, "
          f"{cfg.train.epochs} epochs x {batches} batches. Random initialization.", flush=True)
    print(f"Run directory root: {cfg.train.output_dir / 'control'}", flush=True)
    train(cfg)


if __name__ == "__main__":
    main()
