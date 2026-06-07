# Endoscopy Domain Translation

This package contains a first research-grade baseline for unpaired translation:

```text
capsule endoscopy -> classical endoscopy style
```

The package contains a custom trainable network:

- `ResUNetGenerator`: structure-preserving U-Net/ResNet generator.
- `PatchDiscriminator`: PatchGAN discriminator for target-domain realism.
- `UnpairedEndoscopyDataset`: samples independent capsule and classical-endoscopy batches.
- Structural conditions: RGB + soft edge map + field-of-view mask.
- Losses: adversarial, edge consistency, identity, total variation, optional DINOv2 content loss.

## Run

From the repository root:

```powershell
$env:PYTHONPATH="src"
python -m endo_translate.train --image-size 256 --batch-size 4 --epochs 100
```

Small smoke-style run:

```powershell
$env:PYTHONPATH="src"
python -m endo_translate.train --image-size 128 --batch-size 2 --epochs 1 --max-source-images 64 --max-target-images 64 --no-amp
```

Evaluate a checkpoint:

```powershell
$env:PYTHONPATH="src"
python -m endo_translate.evaluate --checkpoint runs/endo_translate/<run>/checkpoints/latest.pt --output-dir runs/eval/latest
```

Translate one image:

```powershell
$env:PYTHONPATH="src"
python -m endo_translate.infer --checkpoint runs/endo_translate/<run>/checkpoints/latest.pt --image path/to/capsule.jpg --output outputs/translated.png
```

## Recommended experiment order

1. Start with `GAN + edge + identity + TV`, leaving `--dino-weight 0`.
2. Inspect generated samples and edge preservation.
3. Add a small DINO loss, for example `--dino-weight 0.1`, only after the baseline is stable.
4. Compare generated images to the input using edge maps, DINO maps and pathology/class preservation.

## Caution

This is a research model. Generated images can look medically plausible while changing clinically meaningful details. Keep original images next to generated images during evaluation.
