import torch
from PIL import Image


def image_from_tensor(tensor):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError("Non-finite inference image")
    array = ((tensor.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(array.permute(1, 2, 0).numpy())
