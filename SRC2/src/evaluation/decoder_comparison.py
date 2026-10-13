"""Same-image reconstruction comparison: official RAE, initializer, trained RAE."""

import gc
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from src.data.preprocessing import PreprocessConfig
from src.data.reconstruction_training import make_loader
from src.data.sampling import choose_class_samples
from src.data.splits import validate_splits
from src.evaluation.reconstruction_streaming import summarize
from src.losses.edge_loss import Sobel
from src.metrics.reconstruction import reconstruction_metrics
from src.models.generators.factory import create_generator
from src.models.rae import load_rae
from src.utils.config import PROJECT_ROOT, write_json, write_yaml
from src.utils.files import file_hash
from src.utils.images import image_from_tensor
from src.utils.seed import seed_everything


def compare_decoders(
    config, decoder=None, split="validation", per_class=32, output=None
):
    if split not in ("validation", "test") or per_class < 0:
        raise ValueError(
            "Choose validation or test; per_class=0 evaluates the whole split"
        )
    seed_everything(config["seed"])
    manifest = json.loads((PROJECT_ROOT / config["splits"]).read_text(encoding="utf-8"))
    validate_splits(manifest["splits"])
    if per_class:
        # This helper intentionally rejects test for training diagnostics. Here
        # test is explicitly authorized final evaluation and never selects weights.
        rows = choose_class_samples(
            {"validation": manifest["splits"][split]},
            "validation",
            per_class,
            config["seed"],
        )[0]
    else:
        rows = manifest["splits"][split]
    prep = PreprocessConfig(**config["preprocessing"])
    spec = dict(config["generator"])
    trained = (PROJECT_ROOT / (decoder or config["export_decoder"])).resolve()
    if not trained.is_relative_to(PROJECT_ROOT.resolve()) or not trained.is_file():
        raise ValueError("Trained decoder must exist inside SRC2")
    trained_sha = file_hash(trained)
    root = PROJECT_ROOT / "outputs/decoder_comparison"
    out = (
        Path(output).resolve()
        if output
        else root / ("rae_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    if not out.is_relative_to(root.resolve()):
        raise ValueError(
            "Comparison output must stay inside outputs/decoder_comparison"
        )
    out.mkdir(parents=True, exist_ok=False)
    write_yaml(out / "config.yaml", config)
    write_json(
        out / "protocol.json",
        {
            "split": split,
            "per_class": per_class,
            "selected_images": rows,
            "splits_sha256": file_hash(PROJECT_ROOT / config["splits"]),
            "trained_decoder": str(trained),
            "trained_sha256": trained_sha,
            "policy": manifest.get("policy"),
            "comparison": "Complete autoencoders: official Meta encoder at 224 vs GastroNet at 336; not a decoder-only architecture ablation",
            "clipping": "Identical RGB [-1,1] clamp for every metric and PNG",
        },
    )
    perceptual = None
    if config["losses"].get("lambda_lpips", 0):
        from src.losses.reconstruction_lpips import load_reconstruction_lpips

        perceptual, _ = load_reconstruction_lpips(
            config["perceptual"], config["device"]
        )
    gallery_rows = choose_class_samples(
        {"validation": rows}, "validation", 8, config["seed"]
    )[0]
    gallery = {r["path"] for r in gallery_rows}
    results = {}
    sobel = Sobel().to(config["device"])
    write_json(out / "status.json", {"status": "running"})
    try:
        for name in ("official", "initializer", "trained"):
            if name == "official":
                model, _ = load_rae(
                    PROJECT_ROOT / config["generator"]["assets_lock"], config["device"]
                )
            else:
                settings = dict(spec)
                if name == "trained":
                    settings.update(
                        decoder_checkpoint=str(trained),
                        decoder_checkpoint_sha256=trained_sha,
                    )
                model = (
                    create_generator(settings, config["device"])
                    .eval()
                    .requires_grad_(False)
                )
            values = []
            with torch.inference_mode():
                for x, ids in make_loader(rows, prep, config):
                    x = x.to(config["device"], non_blocking=True)
                    raw = model((x + 1) / 2) * 2 - 1 if name == "official" else model(x)
                    if raw.shape != x.shape or not torch.isfinite(raw).all():
                        raise FloatingPointError("Invalid reconstruction in comparison")
                    y = raw.float().clamp(-1, 1)
                    for j, index in enumerate(ids.tolist()):
                        row = rows[index]
                        _, metrics = reconstruction_metrics(
                            x[j : j + 1],
                            (raw[j : j + 1].float() + 1) / 2,
                            lpips_model=perceptual,
                            sobel=sobel,
                        )
                        values.append(
                            {
                                **{k: row.get(k) for k in ("path", "domain", "label")},
                                **metrics,
                            }
                        )
                        if row["path"] in gallery:
                            folder = out / "samples" / f"{index:06d}_{row['domain']}"
                            folder.mkdir(parents=True, exist_ok=True)
                            image_from_tensor(x[j]).save(folder / "input.png")
                            image_from_tensor(y[j]).save(folder / f"{name}.png")
                    if len(values) % 100 == 0 or len(values) == len(rows):
                        print(f"{name}: {len(values)}/{len(rows)}", flush=True)
            results[name] = summarize(values)
            write_json(out / f"{name}_metrics.json", results[name])
            del model, raw, x, y
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        for folder in (out / "samples").iterdir():
            canvas = Image.new("RGB", (prep.size * 4, prep.size + 24), "white")
            for column, name in enumerate(
                ("input", "official", "initializer", "trained")
            ):
                with Image.open(folder / f"{name}.png") as image:
                    canvas.paste(image, (column * prep.size, 24))
                ImageDraw.Draw(canvas).text(
                    (column * prep.size + 4, 5), name, fill="black"
                )
            canvas.save(folder / "comparison.png")
        write_json(
            out / "metrics.json",
            {
                "models": {
                    name: {k: v for k, v in value.items() if k != "per_image"}
                    for name, value in results.items()
                },
                "clinical_validity_verified": False,
                "split": split,
            },
        )
        write_json(out / "status.json", {"status": "completed"})
    except BaseException as error:
        write_json(out / "status.json", {"status": "failed", "error": str(error)})
        raise
    print("Decoder comparison:", out, flush=True)
    return out
