"""Detect 2x2 (YOLO-style) mosaic seams in a test image so each tile can be segmented on its own.

A mosaic seam is a straight row/column where the content above/below (left/right) comes from
different photos, so the colour jump spans (almost) the whole line. Natural edges rarely do.
In the Task-4 test set the mosaics are exactly the 1024x1024 images, so only those are checked.
"""
import cv2
import numpy as np


def _line_profile(img_small: np.ndarray, axis: int, gap: int = 2) -> np.ndarray:
    """Median (over the line) colour jump between pixels `gap` apart across each row/col boundary."""
    a = img_small.astype(np.float32)
    if axis == 1:  # vertical seams -> work on transposed image
        a = a.transpose(1, 0, 2)
    d = np.abs(a[gap:] - a[:-gap]).sum(2)  # (H-gap, W)
    return np.median(d, axis=1)  # one value per boundary position


def find_seams(img_rgb: np.ndarray, work: int = 384, min_ratio: float = 3.0, margin: float = 0.06):
    """Return (ys, xs): seam positions in original pixel coordinates (each list has 0 or 1 entry)."""
    h, w = img_rgb.shape[:2]
    if (h, w) != (1024, 1024):
        return [], []
    small = cv2.resize(img_rgb, (work, work), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    out = []
    for axis, size in ((0, h), (1, w)):
        prof = _line_profile(small, axis)
        m = int(round(margin * work))
        core = prof[m:-m]
        base = np.median(prof) + 1e-3
        i = int(np.argmax(core))
        if core[i] / base >= min_ratio:
            pos = (i + m + 1) / work  # boundary sits between the two compared pixels
            out.append([int(round(pos * size))])
        else:
            out.append([])
    return out[0], out[1]


def split_tiles(h: int, w: int, ys, xs):
    """Tiles (y0, y1, x0, x1) covering the image, split at the detected seams."""
    yb = [0] + list(ys) + [h]
    xb = [0] + list(xs) + [w]
    return [(yb[i], yb[i + 1], xb[j], xb[j + 1]) for i in range(len(yb) - 1) for j in range(len(xb) - 1)]
