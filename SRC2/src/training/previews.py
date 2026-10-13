"""Fixed GAN previews and edge validation; preserve model mode and RNG state."""

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import load_rgb, normalize, preprocess
from src.losses.edge_loss import EdgeLoss
from src.models.upstream import generator
from src.utils.images import image_from_tensor
from src.utils.seed import preserve_random_state


def prepare_preview(rows, preprocessing):
    prepared = []
    for row in rows:
        image, _ = preprocess(load_rgb(row["path"]), preprocessing)
        prepared.append((image, torch.from_numpy(normalize(image))))
    return prepared


def validation(model, rows, preprocessing, output=None, batch_size=1, prepared=None):
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("validation_batch_size must be a positive integer")
    if prepared is not None and len(prepared) != len(rows):
        raise ValueError("Cached preview does not match row count")
    network = generator(model)
    was_training = network.training
    network.eval()
    metric = EdgeLoss().to(model.device)
    values = []
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    try:
        with preserve_random_state(model.device), torch.no_grad():
            for start in range(0, len(rows), batch_size):
                chunk = (
                    prepared[start : start + batch_size]
                    if prepared is not None
                    else prepare_preview(
                        rows[start : start + batch_size], preprocessing
                    )
                )
                x = torch.stack([tensor for _, tensor in chunk]).to(model.device)
                y = network(x)
                per_image = (
                    (metric.sobel(x) - metric.sobel(y)).abs().mean(dim=(1, 2, 3))
                )
                values.extend(per_image.cpu().tolist())
                if output is not None:
                    generated = y.detach().cpu()
                    for offset, (image, _) in enumerate(chunk):
                        canvas = Image.new(
                            "RGB", (preprocessing.size * 2, preprocessing.size)
                        )
                        canvas.paste(image)
                        canvas.paste(
                            image_from_tensor(generated[offset]),
                            (preprocessing.size, 0),
                        )
                        canvas.save(output / f"{start + offset:03d}.png")
    finally:
        network.train(was_training)
    if not values:
        raise ValueError("Validation CE set empty")
    return float(np.mean(values))
