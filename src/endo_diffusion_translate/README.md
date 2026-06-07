# Endoscopy Target-Domain Diffusion

This package is separate from `endo_translate`.

Idea:

1. Train an unconditional DDPM denoiser only on Hyper-Kvasir target images.
2. Translate a capsule image with an SDEdit-style process: add noise to the capsule image, then denoise it with the Hyper-Kvasir denoiser. Sampling uses DDIM-style updates, so `--sample-steps` can be smaller than the full training timestep count.

This avoids training on contradictory unpaired `source -> random target` pairs. The target style comes from the target-domain denoising model.

## Train

```powershell
$env:PYTHONPATH="src"
python -m endo_diffusion_translate.train --image-size 256 --batch-size 8 --epochs 10 --sample-every 200 --sample-items 8 --sample-steps 80 --img2img-strength 0.45
```

## Infer

```powershell
python -m endo_diffusion_translate.infer --checkpoint runs/endo_diffusion_translate/<run>/checkpoints/latest.pt --image path/to/capsule.jpg --output outputs/diffusion_translate.png --image-size 256 --sample-steps 80 --img2img-strength 0.45
```

## Evaluate By Class

```powershell
python -m endo_diffusion_translate.evaluate --checkpoint runs/endo_diffusion_translate/<run>/checkpoints/latest.pt --output-dir runs/eval_diffusion/<run> --image-size 256 --samples-per-class 8 --sample-steps 80 --img2img-strength 0.45
```

## Structure-Only ControlNet

The ControlNet-style variant uses only structural condition channels, usually edge map and field-of-view mask. It does not receive RGB as control, so the control branch is meant to guide structure rather than style.

Start from an existing target-domain diffusion checkpoint when possible:

```powershell
python -m endo_diffusion_translate.train_control --base-checkpoint runs/endo_diffusion_translate/<run>/checkpoints/latest.pt --image-size 256 --batch-size 8 --epochs 10 --sample-every 500 --sample-items 8 --sample-steps 80 --img2img-strength 0.45
```

Or train from scratch:

```powershell
python -m endo_diffusion_translate.train_control --image-size 256 --batch-size 8 --epochs 10 --sample-every 500 --sample-items 8 --sample-steps 80 --img2img-strength 0.45
```

ControlNet inference:

```powershell
python -m endo_diffusion_translate.infer_control --checkpoint runs/endo_diffusion_translate/control/<run>/checkpoints/latest.pt --image path/to/capsule.jpg --output outputs/control_diffusion_translate.png --image-size 256 --sample-steps 80 --img2img-strength 0.45
```

ControlNet evaluation uses the same evaluator with `--control-net`:

```powershell
python -m endo_diffusion_translate.evaluate --control-net --checkpoint runs/endo_diffusion_translate/control/<run>/checkpoints/latest.pt --output-dir runs/eval_diffusion/control_<run> --image-size 256 --samples-per-class 8 --sample-steps 80 --img2img-strength 0.45
```

## Synthetic Capsule Degradation

The ControlNet trainer can optionally degrade clean Hyper-Kvasir target images
so they look more capsule-like, then train the denoiser to recover clean target
images while conditioned on the degraded input. Without the flag, training stays
unchanged.

```powershell
python -m endo_diffusion_translate.train_control --synthetic-capsule-degradation --image-size 128 --batch-size 8 --epochs 10 --sample-every 500 --sample-items 8 --sample-steps 80 --img2img-strength 0.65
```

By default this mode uses full degraded condition channels: RGB, edge map, and
field-of-view mask, but it does not add black capsule field-of-view corners. To
enable that mask explicitly, add `--synthetic-degradation-fov`.

To keep the older structure-only control input during this experiment, add:

```powershell
--synthetic-degradation-structure-only
```
