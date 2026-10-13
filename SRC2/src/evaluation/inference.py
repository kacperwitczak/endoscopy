import hashlib
from pathlib import Path

import torch

from src.data.preprocessing import PreprocessConfig, load_rgb, normalize, preprocess
from src.models.upstream import build_model, generator
from src.utils.artifacts import output_directory
from src.utils.checkpoints import read_checkpoint
from src.utils.config import write_json
from src.utils.files import file_hash
from src.utils.images import image_from_tensor


def infer(
    checkpoint, records, output, device="cpu", split="external", split_digest=None
):
    if not records or len({r["path"] for r in records}) != len(records):
        raise ValueError("Input records must be nonempty and unique")
    output = output_directory(output, require_empty=True)
    state = read_checkpoint(checkpoint)
    if split_digest and state.get("provenance", {}).get("split_digest") != split_digest:
        raise ValueError(
            "Inference split differs from the checkpoint training manifest"
        )
    config = state["config"]
    provenance = state.get("provenance")
    weights = state["networks"]["G_A" if config["model"] == "cyclegan" else "G"]
    del state
    preprocessing = PreprocessConfig(**config.get("preprocessing", {}))
    # Loss evaluators are unnecessary for independent inference.
    inference_config = {**config, "losses": {}}
    if config.get("generator", {}).get("weights") == "notebooks/dinov2.pth":
        # Historical checkpoints keep their original config after asset relocation.
        inference_config["generator"] = {
            **config["generator"],
            "weights": "assets/weights/dinov2.pth",
        }
    model = build_model(inference_config, device, training=False)
    network = generator(model).to(device)
    network.load_state_dict(weights)
    del weights
    network.eval()
    network.requires_grad_(False)
    mapping = []
    with torch.inference_mode():
        for row in records:
            path = Path(row["path"]).resolve()
            name = hashlib.sha256(str(path).encode()).hexdigest()[:24] + ".png"
            image, geometry = preprocess(load_rgb(path), preprocessing)
            x = torch.from_numpy(normalize(image)).unsqueeze(0).to(device)
            prediction = network(x)
            if prediction.shape != x.shape or not bool(
                torch.isfinite(prediction).all()
            ):
                raise FloatingPointError(
                    "Generator returned invalid RGB geometry or NaN/Inf"
                )
            generated = image_from_tensor(prediction[0])
            generated.save(output / name)
            mapping.append(
                {
                    **row,
                    "path": str(path),
                    "generated_path": str(output / name),
                    "geometry": geometry,
                    "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "output_sha256": hashlib.sha256(
                        (output / name).read_bytes()
                    ).hexdigest(),
                }
            )
    result = {
        "model": config["model"],
        "seed": config["seed"],
        "config": config,
        "split": split,
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": file_hash(checkpoint),
        "provenance": provenance,
        "preprocessing": config.get("preprocessing", {}),
        "records": mapping,
    }
    write_json(output / "mapping.json", result)
    return result
