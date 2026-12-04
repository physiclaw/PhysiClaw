"""Projective point math and the additional constraints of a phone screen."""

import numpy as np
import pytest

from physiclaw.core.geometry import (
    apply_homography,
    invert_homography,
    validate_homography,
)
from physiclaw.core.geometry.screen import screen_corners, validate_screen_mapping


@pytest.mark.parametrize("scale", [1.0, -2.0])
def test_homography_projects_and_restores_a_point_at_either_scale(scale):
    mapping = scale * np.array([[2, 0, 1], [0, 3, -1], [1, 0, 1]])
    validate_homography(mapping)

    projected = apply_homography(mapping, 1, 2)
    assert projected == pytest.approx((1.5, 2.5))
    assert apply_homography(invert_homography(mapping), *projected) == pytest.approx(
        (1, 2)
    )


def test_invertible_homography_can_have_a_horizon_inside_the_screen():
    # All four corners project inside the frame, but x = 0.5 maps to infinity.
    mapping = np.array([[1, 0, -0.25], [1, 0.25, -0.5], [2, 0, -1]])
    validate_homography(mapping)

    with pytest.raises(ValueError, match="projective horizon"):
        apply_homography(mapping, 0.5, 0)
    with pytest.raises(ValueError, match="horizon crosses"):
        validate_screen_mapping(mapping)


@pytest.mark.parametrize("factor", [1.78e308, -1.78e308, 1e-307])
def test_scale_cannot_overflow_corner_depth_or_change_projection(factor):
    mapping = np.array([[0.8, 0, 0.1], [0, 0.5, 0.1], [-0.1, 0.8, 1]])
    scaled = mapping * factor
    with np.errstate(over="raise", invalid="raise"):
        validate_screen_mapping(scaled)
        np.testing.assert_allclose(screen_corners(scaled), screen_corners(mapping))
        corner = apply_homography(scaled, 1, 1)
        assert corner == pytest.approx((0.9 / 1.7, 0.6 / 1.7))
        assert apply_homography(invert_homography(scaled), *corner) == pytest.approx(
            (1, 1)
        )
