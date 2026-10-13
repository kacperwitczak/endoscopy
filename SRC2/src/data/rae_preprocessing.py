"""Pinned RAE image geometry with stateless per-image augmentation RNG."""

from PIL import Image


def preprocess_rae(image, size, training, rng):
    """Mirror train_stage1 transforms and train_utils.center_crop_arr.

    Training uses torchvision's shorter-edge bicubic resize and random crop.
    Evaluation uses the authors' progressive BOX resize, bicubic and center crop.
    Python RNG preserves our epoch/slot augmentation and exact resume protocol.
    """
    original_size = image.size
    if training:
        shorter = 384 if size == 256 else int(size * 1.5)
        width, height = image.size
        resized = (
            (shorter, int(shorter * height / width))
            if width <= height
            else (int(shorter * width / height), shorter)
        )
        image = image.resize(resized, Image.Resampling.BICUBIC)
        top = rng.randint(0, image.height - size)
        left = rng.randint(0, image.width - size)
    else:
        while min(image.size) >= 2 * size:
            image = image.resize(
                tuple(x // 2 for x in image.size), Image.Resampling.BOX
            )
        scale = size / min(image.size)
        image = image.resize(
            tuple(round(x * scale) for x in image.size), Image.Resampling.BICUBIC
        )
        top, left = (image.height - size) // 2, (image.width - size) // 2
    crop = (left, top, left + size, top + size)
    geometry = {
        "field_bbox": (0, 0, *original_size),
        "pre_resize": image.size,
        "crop": crop,
        "flip": False,
        "resized": (size, size),
        "offset": (0, 0),
        "size": size,
    }
    return image.crop(crop), geometry
