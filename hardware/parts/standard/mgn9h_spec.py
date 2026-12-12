"""MGN9H rail mounting-hole pitch and layout, in millimetres."""

from hardware.parts._fits import positive_mm

rail_hole_pitch = 20.0


def rail_hole_count(rail_length: float) -> int:
    """Use one hole per full pitch and at least one for short rails."""
    positive_mm("rail_length", rail_length)
    return max(1, int(rail_length // rail_hole_pitch))


def rail_hole_xs(rail_length: float) -> list[float]:
    """Return mounting-hole centers along the rail's local X axis, in millimetres.

    Center the pattern at X = 0 with one hole per full pitch of rail length
    and at least one hole. The rail assembly uses a fastener at every center.
    """
    n_holes = rail_hole_count(rail_length)
    first = -((n_holes - 1) * rail_hole_pitch) / 2
    return [first + i * rail_hole_pitch for i in range(n_holes)]
