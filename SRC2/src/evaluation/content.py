"""Local input/output content checks for one inference mapping."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.data.preprocessing import PreprocessConfig, load_rgb, normalize, preprocess
from src.losses.edge_loss import Sobel
from src.metrics.content_metrics import content_metrics
from src.utils.config import PROJECT_ROOT, write_json


def evaluate_generated(mapping_path, output, device="cpu", perceptual=None):
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    output = Path(output).resolve()
    if not output.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("Evaluation output must stay inside SRC2")
    output.mkdir(parents=True, exist_ok=True)
    preprocessing = PreprocessConfig(**mapping["preprocessing"])
    rows = []
    sobel = Sobel().to(device)
    for record in mapping["records"]:
        original, _ = preprocess(
            load_rgb(record["path"], expected_sha256=record["input_sha256"]),
            preprocessing,
        )
        generated = load_rgb(
            record["generated_path"], expected_sha256=record["output_sha256"]
        )
        if original.size != generated.size:
            raise ValueError("Input/output geometry mismatch")
        a = torch.from_numpy(normalize(original)).unsqueeze(0).to(device)
        b = torch.from_numpy(normalize(generated)).unsqueeze(0).to(device)
        rows.append(
            {
                "path": record["path"],
                **content_metrics(a, b, lpips_model=perceptual, sobel=sobel),
            }
        )
    if not rows:
        raise ValueError("No translated images")
    result = {
        "count": len(rows),
        "metrics": {
            key: float(np.mean([r[key] for r in rows]))
            for key in rows[0]
            if key != "path"
        },
        "interpretation": "Content differences are review aids, not proof of pathology preservation",
    }
    write_json(output / "metrics.json", result)
    write_json(output / "per_image.json", rows)
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result
