"""Check that an uploaded screenshot contains the current verification pattern.

The page draws a fresh pattern of light and dark squares. The verifier
samples the same grid locations in the screenshot and counts matching bits.
"""

import logging
import math
import random

import numpy as np

from physiclaw.core.geometry import (
    NONCE_COUNT,
    NONCE_CSS_X,
    NONCE_CSS_Y,
    NONCE_GRID_COLS,
    NONCE_SQUARE_SIZE,
    NONCE_THRESHOLD,
    ViewportShift,
)

log = logging.getLogger(__name__)


def generate_nonce() -> list[int]:
    """Generate a random binary sequence (NONCE_COUNT bits) for verification."""
    return [random.randint(0, 1) for _ in range(NONCE_COUNT)]


def verify_nonce(
    img: np.ndarray,
    t: ViewportShift,
    expected_bits: list[int],
    css_x: int | None = None,
) -> tuple[bool, int]:
    """Return whether every square matched, along with the number that matched.

    Pass the grid's left edge in viewport CSS pixels as displayed by the phone.
    If omitted, use the default left edge. Out-of-image squares count as misses.
    """
    if len(expected_bits) != NONCE_COUNT or any(
        type(bit) is not int or bit not in (0, 1) for bit in expected_bits
    ):
        raise ValueError(f"expected_bits must contain {NONCE_COUNT} binary integers")
    left = NONCE_CSS_X if css_x is None else css_x

    matched = 0
    for i, expected in enumerate(expected_bits):
        # Transform each CSS center before rounding: truncating the cell
        # width once accumulates an error across fractional-DPR screenshots.
        cx = math.floor(
            (left + (i % NONCE_GRID_COLS + 0.5) * NONCE_SQUARE_SIZE) * t.dpr
            + t.offset_x
        )
        cy = math.floor(
            (NONCE_CSS_Y + (i // NONCE_GRID_COLS + 0.5) * NONCE_SQUARE_SIZE) * t.dpr
            + t.offset_y
        )
        if not (0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]):
            log.warning(
                f"  Nonce square {i}: pixel ({cx}, {cy}) out of bounds "
                f"({img.shape[1]}×{img.shape[0]})"
            )
            continue
        # OpenCV is BGR; mean of channels is fine since the square is grey.
        b, g, r = int(img[cy, cx, 0]), int(img[cy, cx, 1]), int(img[cy, cx, 2])
        luminance = (r + g + b) / 3
        actual = 1 if luminance >= NONCE_THRESHOLD else 0
        if actual == expected:
            matched += 1
        else:
            log.info(
                f"  Nonce square {i}: expected bit {expected}, "
                f"got bit {actual} (luminance {luminance:.0f}) — MISMATCH"
            )

    all_matched = matched == len(expected_bits)
    log.info(
        f"  Nonce verification: {matched}/{len(expected_bits)} bits matched"
        f" — {'PASS' if all_matched else 'FAIL'}"
    )
    return all_matched, matched
