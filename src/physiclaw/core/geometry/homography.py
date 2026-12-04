"""Projective point math for 2D coordinates in any frame."""

import numpy as np


def scaled_homography(homography: np.ndarray) -> tuple[np.ndarray, int]:
    """Split H into a bounded matrix and exponent so H = matrix × 2**exponent.

    Scaling before multiplication prevents overflow when several large
    coefficients add up. Powers of two preserve binary precision. The
    factor cancels when we divide by depth, but the inverse needs it.
    """
    _, exponent = np.frexp(np.max(np.abs(homography)))
    return np.ldexp(homography, -exponent), int(exponent)


def validate_homography(homography: np.ndarray) -> None:
    """Require a finite 3×3 matrix with a finite inverse.

    A valid homography can still send individual points to infinity.
    Callers that map a whole region must check its bounds separately.
    """
    if homography.shape != (3, 3):
        raise ValueError("Mapping must be a 3-by-3 homography")
    matrix, _ = scaled_homography(homography)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Homography must be finite and invertible")
    invert_homography(homography)


def apply_homography(homography: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Project a point and divide by its homogeneous scale."""
    matrix, _ = scaled_homography(homography)
    u, v, depth = matrix @ np.array([x, y, 1.0])
    if not np.isfinite(depth) or depth == 0:
        raise ValueError("Point lies on the projective horizon")
    return float(u / depth), float(v / depth)


def invert_homography(homography: np.ndarray) -> np.ndarray:
    """Return the finite 3×3 inverse, restoring the reciprocal scale."""
    matrix, exponent = scaled_homography(homography)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = np.ldexp(np.linalg.inv(matrix), -exponent)
    if not np.isfinite(inverse).all():
        raise ValueError("Homography inverse must be finite")
    return inverse
