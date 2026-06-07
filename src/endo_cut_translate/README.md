# Endoscopy CUT / FastCUT

This package is separate from `endo_translate`.

Idea:

1. Translate capsule endoscopy to Hyper-Kvasir style with a generator and PatchGAN discriminator.
2. Preserve content with PatchNCE contrastive loss instead of edge/color/identity losses.
3. `fastcut` uses only source PatchNCE. `cut` also adds identity PatchNCE on target-domain images.

## Train FastCUT

```powershell
$env:PYTHONPATH="src"
python -m endo_cut_translate.train --mode fastcut --image-size 256 --batch-size 8 --epochs 10 --sample-every 100 --sample-items 8 --nce-weight 10.0
```

## Train CUT

```powershell
python -m endo_cut_translate.train --mode cut --image-size 256 --batch-size 8 --epochs 10 --sample-every 100 --sample-items 8 --nce-weight 10.0 --nce-idt-weight 1.0
```

## Infer

```powershell
python -m endo_cut_translate.infer --checkpoint runs/endo_cut_translate/<run>/checkpoints/latest.pt --image path/to/capsule.jpg --output outputs/cut_translate.png --image-size 256
```

## Evaluate By Class

```powershell
python -m endo_cut_translate.evaluate --checkpoint runs/endo_cut_translate/<run>/checkpoints/latest.pt --output-dir runs/eval_cut/<run> --image-size 256 --samples-per-class 8
```
