"""Shared motion and camera timing for the rails, belts and stylus."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

# The score accents the instant the two long rails meet the crossbars.
FRAME_CLOSE = (3.23, 3.285)

# Carry both rails and the camera from the workbench to the frame together.
RAIL_TRANSFER = (20.53, 21.05)
RAIL_X = 38
BEAM_STAGE = (0, -248, 11)
X_RAIL_LIFT = 109

# Follow the manual, rear then front at each joint, starting on the left.
# Each entry gives the reveal time, nut, first ring and nut approach.
GANTRY_IDLERS = (
    (28.125, 158, 154, (0, 23, 0)),
    (28.550, 162, 159, (13, -13, 0)),
    (29.125, 166, 163, (0, 23, 0)),
    (29.500, 171, 167, (-13, -13, 0)),
)
IDLER_DROP = 0.127

# Belt shots, in routing order. Each row gives the feed interval,
# path fractions at the start and end of the wrap and the outgoing tip,
# then the view centre, height, azimuth and elevation. Fractions exclude
# the two unthreaded tails and use the loose motor positions.
UPPER_DELAY = 3
RETURN_END = 31.012
MOTOR_A_VIEW = ((-74, 136, 86), 57, 16, 36)
BELT_ROUTE = (
    (30.092, 30.147, 0.0655, 0.0753, 0.109, (-62, 4, 85), 68, 24, 43),
    (30.215, 30.281, 0.2087, 0.2285, 0.343, (-104, -74, 84), 101, 39, 33),
    (30.363, 30.420, 0.4599, 0.4698, 0.486, (-103, 63, 84), 100, 35, 35),
    # Overlap the two feeds so the belt keeps moving between the pulley
    # and the rear idler while both are in the same shot.
    (30.493, 30.574, 0.5175, 0.5377, 0.560, *MOTOR_A_VIEW),
    (30.550, 30.648, 0.5854, 0.6054, 0.664, *MOTOR_A_VIEW),
    (30.731, 30.787, 0.7953, 0.8049, 0.853, (34, 124, 84), 113, 24, 36),
    (30.855, 30.901, 0.9131, 0.9228, 0.950, (95, 46, 84), 84, 42, 43),
)

# Tighten left to right once both motors have taken up the slack.
MOUNT_TURNS = ((227, 34.375), (226, 34.525), (237, 34.709), (236, 34.859))
TURN_DURATION = 0.079


def ease(time: Array, a: float, b: float) -> Array:
    x = np.clip((time - a) / (b - a), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def belt_progress(time: Array, *, upper: bool = False) -> Array:
    """Advance on the straights and slow down around each wheel."""
    if upper:
        time = time - UPPER_DELAY
    progress = np.zeros_like(time)
    previous = 0.0
    for i, (start, end, entry, exit_, stop, *_) in enumerate(BELT_ROUTE):
        u = (time - start) / (end - start)
        approach, departure = entry - previous, stop - exit_
        # Reserve a third of the shot for turning, blending into both runs.
        turn = 0.68 * approach / (approach + departure)
        progress += approach * ease(u, 0, turn + 0.14)
        progress += (exit_ - entry) * ease(u, turn - 0.08, turn + 0.40)
        if upper and i == len(BELT_ROUTE) - 1:
            # Feed continuously through the pan to the left slot.
            leave = start + (turn + 0.18) * (end - start)
            return progress + (1 - exit_) * ease(time, leave, RETURN_END)
        progress += departure * ease(u, turn + 0.18, 1)
        previous = stop
    return progress + (1 - previous) * ease(time, 30.972, RETURN_END)


def adjust(time: Array, state: NDArray[np.float32]) -> None:
    """Time the local movements against the views without changing the installed poses."""

    for screw, start in MOUNT_TURNS:
        # Turn each screw clockwise while keeping its head seated.
        turn = ease(time, start, start + TURN_DURATION)
        state[:, screw, 6] = -np.pi / 3 * turn
        state[:, screw, 7] = np.where(turn > 0, 3, 0)
