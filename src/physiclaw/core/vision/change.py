"""Compare phone-screen images taken before and after a gesture.

Ignore the status bar, reduce sensor noise, and compensate for small changes
in exposure and camera position. Either a widespread change or a single
changed region, such as a badge, can count. A negative result means no
visible difference was detected. A brief message may already have disappeared.
"""

import cv2
import numpy as np

from physiclaw.common.config import CONFIG
from physiclaw.core.vision.preprocess import (
    gaussian_blur,
    grayscale,
    resize_to_max_edge,
)

# Skip the status bar so a clock tick does not count as a gesture result.
STATUS_BAR_FRAC = 0.06

# Minimum gray-level difference to count. Also limits exposure correction.
NOISE_THRESHOLD = 25

# Fraction of changed pixels needed to count a screen-wide difference.
RATIO_THRESHOLD = CONFIG.vision.change_ratio_threshold

# The absolute minimum keeps small specks from counting as a changed region.
LOCAL_BLOB_FRAC = 0.0002
LOCAL_BLOB_MIN_PX = 60

# Maximum camera shift in working-image pixels, measured along either axis.
MAX_ALIGN_SHIFT = 8

# Repeating patterns such as keyboard rows can weaken the correlation peak.
# Try a template match below this response.
_PHASE_RESPONSE_MIN = 0.3

# Below this template score, compare the frames without shifting them.
_TEMPLATE_CONF_MIN = 0.5

# Flat images have too little texture to estimate a shift.
_MIN_TEXTURE_VAR = 1.0

_BLUR_KSIZE = 5
_OPEN_KERNEL = np.ones((3, 3), np.uint8)

# Cap image size at the scale used to tune the blur, shift and area thresholds.
_WORK_LONG_EDGE = 1024


def _prepare(
    before: np.ndarray, after: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return comparable grayscale crops, or None if the estimated shift is too large."""
    before = resize_to_max_edge(before, _WORK_LONG_EDGE)
    after = resize_to_max_edge(after, _WORK_LONG_EDGE)
    if before.shape != after.shape:
        after = cv2.resize(after, (before.shape[1], before.shape[0]))
    top = int(before.shape[0] * STATUS_BAR_FRAC)
    a = gaussian_blur(grayscale(before[top:]), _BLUR_KSIZE)
    b = gaussian_blur(grayscale(after[top:]), _BLUR_KSIZE)

    # Limit exposure correction so a transition to a brighter page stays visible.
    delta = round(float(a.mean()) - float(b.mean()))
    delta = max(-NOISE_THRESHOLD, min(NOISE_THRESHOLD, delta))
    if delta:
        b = np.clip(b.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    if min(float(a.var()), float(b.var())) > _MIN_TEXTURE_VAR:
        shift = _estimate_shift(a, b)
        if shift is None:
            return None
        dx, dy = shift
        if dx or dy:
            h, w = a.shape
            a = a[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
            b = b[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
    return a, b


def _estimate_shift(a: np.ndarray, b: np.ndarray) -> tuple[int, int] | None:
    """Return the pixel offset from frame a to frame b.

    A weak correlation can mean the page changed. Try a template match, then
    use zero offset if neither method finds a match. Return None if a reliable
    shift exceeds the limit or the template match reaches the search boundary.
    """
    (sx, sy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    if resp >= _PHASE_RESPONSE_MIN:
        dx, dy = round(sx), round(sy)
        if abs(dx) > MAX_ALIGN_SHIFT or abs(dy) > MAX_ALIGN_SHIFT:
            return None
        return dx, dy
    m = MAX_ALIGN_SHIFT
    if a.shape[0] <= 4 * m or a.shape[1] <= 4 * m:
        return 0, 0  # too small to anchor a template
    tpl = b[m:-m, m:-m]
    res = cv2.matchTemplate(a, tpl, cv2.TM_CCOEFF_NORMED)
    _minv, maxv, _minloc, (mx, my) = cv2.minMaxLoc(res)
    if maxv < _TEMPLATE_CONF_MIN:
        return 0, 0
    # A border peak may hide a shift beyond the search window, making
    # the comparison unreliable. On a flat axis all offsets tie, so
    # use zero for that axis.
    x_flat = float(res[my, :].max() - res[my, :].min()) < 1e-3
    y_flat = float(res[:, mx].max() - res[:, mx].min()) < 1e-3
    if (not x_flat and mx in (0, 2 * m)) or (not y_flat and my in (0, 2 * m)):
        return None
    return 0 if x_flat else m - mx, 0 if y_flat else m - my


def _opened_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mark pixels that differ after removing isolated specks and thin edges."""
    mask = (cv2.absdiff(a, b) > NOISE_THRESHOLD).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)


def change_ratio(before: np.ndarray, after: np.ndarray) -> float | None:
    """Return the fraction of visibly changed pixels in two BGR phone-screen crops.

    Return None when camera movement makes the comparison unreliable.
    """
    pair = _prepare(before, after)
    if pair is None:
        return None
    mask = _opened_mask(*pair)
    return int(np.count_nonzero(mask)) / mask.size


def frames_changed(before: np.ndarray, after: np.ndarray) -> bool | None:
    """Return whether enough pixels changed across the screen or in one region.

    Return None when camera movement makes the comparison unreliable.
    """
    pair = _prepare(before, after)
    if pair is None:
        return None
    mask = _opened_mask(*pair)
    total = mask.size
    if int(np.count_nonzero(mask)) > RATIO_THRESHOLD * total:
        return True
    n, _labels, stats, _c = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return False
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return largest >= max(LOCAL_BLOB_MIN_PX, LOCAL_BLOB_FRAC * total)
