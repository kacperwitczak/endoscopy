"""Evaluate cached frozen-encoder reconstructions without running optimization."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.losses.edge_loss import Sobel
from src.metrics.reconstruction import reconstruction_metrics
from src.utils.images import image_from_tensor
from src.utils.modes import evaluating
from src.utils.tensor_geometry import resize_bilinear
from src.utils.validation import integer


def decode_latent(network, latent, size):
    if hasattr(network, "decode_latent"):
        return network.decode_latent(latent, size)
    # The exact same trainable path as DinoGenerator.forward, with cached encoder output.
    decoded = network.decoder(network.adapter(latent.to(dtype=network.mean.dtype)))
    return network.to_rgb(resize_bilinear(decoded, (size, size)))


def evaluate(
    network,
    cache,
    device,
    output=None,
    batch_size=4,
    lpips_model=None,
    *,
    index_offset=0,
    sample_indices=None,
    sobel=None,
):
    integer(batch_size, "evaluation batch size")
    integer(index_offset, "sample index offset", minimum=0)
    if (
        not cache["records"]
        or len(cache["images"]) != len(cache["records"])
        or len(cache["latents"]) != len(cache["records"])
    ):
        raise ValueError(
            "Reconstruction cache must contain aligned nonempty images/latents/records"
        )
    values = []
    sobel = sobel if sobel is not None else Sobel().to(device)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    with evaluating(network, lpips_model), torch.no_grad():
        for start in range(0, len(cache["records"]), batch_size):
            x = cache["images"][start : start + batch_size].to(device)
            y = decode_latent(
                network,
                cache["latents"][start : start + batch_size].to(device),
                x.shape[-1],
            )
            if not torch.isfinite(y).all():
                raise FloatingPointError("Non-finite reconstructed image")
            for j in range(len(x)):
                index = start + j
                row = cache["records"][index]
                displayed, metrics = reconstruction_metrics(
                    x[j : j + 1],
                    (y[j : j + 1].float() + 1) / 2,
                    lpips_model=lpips_model,
                    sobel=sobel,
                )
                values.append(
                    {
                        "path": row["path"],
                        "domain": row["domain"],
                        "label": row.get("label"),
                        **metrics,
                    }
                )
                if output is not None and (
                    sample_indices is None or row["path"] in sample_indices
                ):
                    size = x.shape[-1]
                    canvas = Image.new("RGB", (size * 3, size + 24), "white")
                    difference = ((x[j] - displayed[0]).abs() / 2).clamp(0, 1)
                    canvas.paste(image_from_tensor(x[j]), (0, 24))
                    canvas.paste(image_from_tensor(y[j]), (size, 24))
                    canvas.paste(image_from_tensor(difference * 2 - 1), (size * 2, 24))
                    draw = ImageDraw.Draw(canvas)
                    for column, title in enumerate(
                        ("Input", "Reconstruction", "Absolute RGB difference")
                    ):
                        draw.text((column * size + 4, 5), title, fill="black")
                    sample_index = (
                        index_offset + index
                        if sample_indices is None
                        else sample_indices[row["path"]]
                    )
                    canvas.save(output / f"{sample_index:06d}_{row['domain']}.png")
    keys = ("pixel_l1", "ssim", "edge_l1", "psnr_db", "clipped_fraction") + (
        ("lpips",) if lpips_model is not None else ()
    )
    groups = {
        "all": values,
        **{d: [v for v in values if v["domain"] == d] for d in ("CE", "ENDO")},
    }
    return {
        "per_image": values,
        "mean": {
            d: {k: float(np.mean([v[k] for v in rows])) for k in keys}
            for d, rows in groups.items()
            if rows
        },
    }
