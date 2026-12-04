# Imported from SRC2; originally used for CycleDiff.
"""Conservative detection of the recurring HyperKvasir picture-in-picture overlay.

The teal rectangle is UI, including its dark lettering. We mask its whole box,
not arbitrary green pixels in tissue. Telea synthesizes the covered area; it
cannot recover the original anatomy. Unmasked pixels remain bitwise unchanged.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TeleaSettings:
    radius: float = 3.0
    padding_fraction: float = 0.004
    minimum_fill: float = 0.70
    maximum_mask_fraction: float = 0.18
    frame_search_fraction: float = 0.04

    def __post_init__(self):
        if not 0 < self.radius <= 10:
            raise ValueError("Telea radius must be in (0,10]")
        if not 0 <= self.padding_fraction <= 0.01:
            raise ValueError("Overlay padding must be in [0,0.01]")
        if not 0.6 <= self.minimum_fill <= 1:
            raise ValueError("Overlay fill must be in [0.6,1]")
        if not 0 < self.maximum_mask_fraction <= 0.2:
            raise ValueError("Overlay area limit must be in (0,0.2]")
        if not 0 <= self.frame_search_fraction <= 0.05:
            raise ValueError("Black frame search must be in [0,0.05]")

    def as_dict(self):
        return asdict(self)


def _include_black_frame(rgb, box, maximum):
    """Only grow a box having a near-black frame on BOTH its top and right."""
    if maximum <= 0:
        return box
    x, y, right, bottom = box
    h, w = rgb.shape[:2]
    xs = slice(x + (right - x) // 5, right - (right - x) // 5)
    ys = slice(y + (bottom - y) // 5, bottom - (bottom - y) // 5)

    def black(pixels):
        return pixels.size > 0 and (pixels.max(axis=-1) < 30).mean() >= 0.9

    # JPEG fringes can separate the teal component from the actual black frame.
    top_seed = next(
        (v for v in range(y - 1, max(-1, y - 4), -1) if black(rgb[v, xs])), None
    )
    right_seed = next(
        (v for v in range(right, min(w, right + 3)) if black(rgb[ys, v])), None
    )
    if top_seed is None or right_seed is None:
        return box
    bottom = next(
        (v for v in range(bottom, min(h, bottom + 3)) if black(rgb[v, xs])), bottom
    )
    top, left, right = top_seed + 1, x, right_seed
    for _ in range(maximum):
        if top > 0 and black(rgb[top - 1, xs]):
            top -= 1
        if right < w and black(rgb[ys, right]):
            right += 1
        if bottom < h and black(rgb[bottom, xs]):
            bottom += 1
        if left > 0 and black(rgb[ys, left - 1]):
            left -= 1
    return left, top, right, bottom


def overlay_mask(rgb, domain, settings):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Telea expects HWC uint8 RGB")
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if domain not in ("CE", "ENDO"):
        raise ValueError("Unknown image domain")
    if domain == "CE":
        return mask
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    teal = (
        (r < 80)
        & (g > r + 45)
        & (b > r + 35)
        & (g > 70)
        & (g < 225)
        & (b > g * 0.65)
        & (b < g * 1.15)
    ).astype(np.uint8)
    # Connect the uniform background across tiny lettering/JPEG interruptions.
    kernel = np.ones((3, 3), dtype=np.uint8)
    connected = cv2.morphologyEx(teal, cv2.MORPH_CLOSE, kernel)
    count, _, boxes, _ = cv2.connectedComponentsWithStats(connected, 8)
    for x, y, bw, bh, area in boxes[1:count]:
        if not (
            x <= 0.06 * w
            and y >= 0.55 * h
            and y + bh >= 0.88 * h
            and bw >= 0.12 * w
            and 0.10 * h <= bh <= 0.42 * h
        ):
            continue
        fill = area / (bw * bh)
        standard_width = bw <= 0.40 * w and x + bw <= 0.42 * w
        # The same overlay fills more of the width in cropped portrait frames.
        # Require a flush edge and a nearly solid background for that geometry.
        portrait_width = (
            w < h and x <= 0.015 * w and bw > 0.40 * w
            and x + bw <= 0.49 * w and 0.30 * h <= bh <= 0.34 * h
            and y + bh >= 0.99 * h and fill >= 0.95
        )
        if not (standard_width or portrait_width) or fill < settings.minimum_fill:
            continue
        # A flat turquoise UI background differs from textured green tissue.
        pixels = rgb[y : y + bh, x : x + bw][teal[y : y + bh, x : x + bw].astype(bool)]
        max_spread = 18 if standard_width else 12
        if len(pixels) == 0 or np.median(np.std(pixels, axis=0)) > max_spread:
            continue
        pad = max(1, round(min(h, w) * settings.padding_fraction))
        left, top, right, bottom = _include_black_frame(
            rgb,
            (x, y, x + bw, y + bh),
            round(min(h, w) * settings.frame_search_fraction),
        )
        mask[
            max(0, top - pad) : min(h, bottom + pad),
            max(0, left - pad) : min(w, right + pad),
        ] = 255
    if np.count_nonzero(mask) / mask.size > settings.maximum_mask_fraction:
        raise ValueError("Detected overlay exceeds the configured area safety limit")
    return mask


def clean_rgb(rgb, domain, settings):
    mask = overlay_mask(rgb, domain, settings)
    if not mask.any():
        return rgb.copy(), mask
    # OpenCV treats the channels independently here; RGB need not become BGR.
    repaired = cv2.inpaint(rgb, mask, settings.radius, cv2.INPAINT_TELEA)
    repaired[mask == 0] = rgb[mask == 0]
    return repaired, mask
