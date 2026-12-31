"""Numerical checks of the JLC04161H-7628 USB transmission-line model."""

import pytest

from tests.pcb.usb_impedance import impedance


@pytest.mark.parametrize(
    "width,pitch,center,expected",
    [
        (0.28, 0.50, False, 89.58),  # Coupled pair on all boards
        (0.36, 1.70, True, 90.30),  # S3 separated lines
        (0.364, 0, False, 45.13),  # MC-01 D− crossover, single-ended
    ],
)
def test_usb_mesh_convergence(width, pitch, center, expected):
    coarse = impedance(
        width, pitch, 0.2005, center_ground=center, step=0.0005, rate=1.175
    )
    fine = impedance(width, pitch, 0.2005, center_ground=center)
    assert fine == pytest.approx(expected, abs=0.05)
    assert abs(fine - coarse) < 0.05


def test_s3_split_requires_wider_traces():
    # Keeping the coupled width after the pair separates exceeds 90 ohms +10%.
    assert impedance(0.28, 1.70, 0.2005, center_ground=True) > 99
