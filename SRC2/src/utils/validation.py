"""Small shared input contracts; reject booleans masquerading as numeric config."""

import math
from numbers import Integral, Real


def integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def finite_number(value, name, minimum=None, maximum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    if (
        minimum is not None
        and value < minimum
        or maximum is not None
        and value > maximum
    ):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return float(value)


def matching_rgb(source, target, single=False, minimum_size=1):
    if source.ndim != 4 or source.shape != target.shape or source.shape[1] != 3:
        raise ValueError("Expected matching RGB BCHW tensors")
    if (
        single
        and source.shape[0] != 1
        or source.shape[0] < 1
        or min(source.shape[-2:]) < minimum_size
    ):
        raise ValueError("Invalid RGB batch or image size")
    if (
        source.device != target.device
        or not source.is_floating_point()
        or not target.is_floating_point()
    ):
        raise ValueError("RGB tensors must be floating point on the same device")
