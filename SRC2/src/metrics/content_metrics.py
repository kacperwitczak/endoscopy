import numpy as np
import torch
from skimage.metrics import structural_similarity

from src.losses.edge_loss import Sobel
from src.utils.modes import evaluating
from src.utils.validation import matching_rgb


def content_metrics(source, translated, lpips_model=None, encoder=None, *, sobel=None):
    """Single image BCHW [-1,1], same processed geometry for both images."""
    matching_rgb(source, translated, single=True, minimum_size=7)
    if not bool(torch.isfinite(source).all() & torch.isfinite(translated).all()):
        raise FloatingPointError("Non-finite metric input")
    source, translated = (
        source.detach().float().clamp(-1, 1),
        translated.detach().float().clamp(-1, 1),
    )
    a = (source[0].cpu().numpy().transpose(1, 2, 0) + 1) / 2
    b = (translated[0].cpu().numpy().transpose(1, 2, 0) + 1) / 2
    sobel = sobel if sobel is not None else Sobel().to(source.device)
    with evaluating(lpips_model, encoder), torch.no_grad():
        ea, eb = sobel(source), sobel(translated)
        result = {
            "ssim": float(structural_similarity(a, b, channel_axis=2, data_range=1.0)),
            "edge_l1": float((ea - eb).abs().mean()),
            "pixel_l1": float(np.abs(a - b).mean()),
        }
        if lpips_model is not None:
            result["lpips"] = float(lpips_model(source, translated).mean())
        if encoder is not None:
            fa, fb = encoder((source + 1) / 2), encoder((translated + 1) / 2)
            if not isinstance(fa, torch.Tensor) or not isinstance(fb, torch.Tensor):
                raise ValueError(
                    "Evaluation encoder must return a single embedding tensor"
                )
            result["feature_cosine_distance"] = float(
                1
                - torch.nn.functional.cosine_similarity(
                    fa.flatten(1), fb.flatten(1)
                ).mean()
            )
    if not all(np.isfinite(v) for v in result.values()):
        raise FloatingPointError("Non-finite metric")
    return result
