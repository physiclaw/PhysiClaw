"""Coordinate geometry shared by the bridge, calibration and hardware.

- ``affine`` maps points with a 2×3 matrix (screen to arm).
- ``homography`` maps points with a 3×3 matrix (screen to camera).
- ``screen`` defines target positions, viewport conversion and visibility checks.
"""

from physiclaw.core.geometry.affine import apply_affine, invert_affine, validate_affine
from physiclaw.core.geometry.homography import (
    apply_homography,
    invert_homography,
    validate_homography,
)
from physiclaw.core.geometry.screen import (
    AT_CSS_X,
    AT_CSS_Y,
    AT_RADIUS,
    GRID_COLS_PCT,
    GRID_ROWS_PCT,
    NONCE_COUNT,
    NONCE_CSS_X,
    NONCE_CSS_Y,
    NONCE_DARK,
    NONCE_GRID_COLS,
    NONCE_LIGHT,
    NONCE_SQUARE_SIZE,
    NONCE_THRESHOLD,
    SQUARE_CSS_SIZE,
    SQUARE_CSS_X,
    SQUARE_CSS_Y,
    ViewportShift,
    nonce_css_x,
)

__all__ = [
    "AT_CSS_X",
    "AT_CSS_Y",
    "AT_RADIUS",
    "GRID_COLS_PCT",
    "GRID_ROWS_PCT",
    "NONCE_COUNT",
    "NONCE_CSS_X",
    "NONCE_CSS_Y",
    "NONCE_DARK",
    "NONCE_GRID_COLS",
    "NONCE_LIGHT",
    "NONCE_SQUARE_SIZE",
    "NONCE_THRESHOLD",
    "SQUARE_CSS_SIZE",
    "SQUARE_CSS_X",
    "SQUARE_CSS_Y",
    "ViewportShift",
    "apply_affine",
    "apply_homography",
    "invert_affine",
    "invert_homography",
    "nonce_css_x",
    "validate_affine",
    "validate_homography",
]
