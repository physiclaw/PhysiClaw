"""CoreXY approach, plunger stroke and withdrawal for the opening shot."""

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation import middle, timeline
from hardware.blender.chapters import FPS

Array = NDArray[np.float64]


def poses(
    time: Array,
    bounds: Array,
    icon_x: float,
    icon_y: float,
    screen_z: float,
    assembled: float,
) -> timeline.Values:
    """Use seconds for the demonstration and workbench millimetres for the target."""
    state = timeline.poses(np.full_like(time, assembled), bounds)
    approach = middle.ease(time, 4.25, 6.45) - middle.ease(time, 7.42, 8.67)
    # The neutral plunger lies 7.5 mm in front of the workbench origin.
    x = (25 + (icon_x - 25) * approach).astype("f")
    y = (32 + (icon_y - 32) * approach + 7.5).astype("f")
    timeline.gantry(state, x, y)
    state[:, 323, 8] = x
    state[:, 323, 9] = y

    # Each grub screw turns about the shaft, not its own centre.
    for wheel in (240, 243):
        angle = state[:, wheel, 6]
        for screw in (wheel + 1, wheel + 2):
            dx, dy, _ = (bounds[screw] - bounds[wheel]).mean(axis=0)
            state[:, screw, 1] = dx * (np.cos(angle) - 1) - dy * np.sin(angle)
            state[:, screw, 2] = dy * (np.cos(angle) - 1) + dx * np.sin(angle)
            state[:, screw, 6] = angle
            state[:, screw, 7] = 3

    # Hold contact for four frames at 24 fps. Release before the gantry moves.
    press = middle.ease(time, 164 / FPS, 167 / FPS) - middle.ease(
        time, 170 / FPS, 174 / FPS
    )
    stroke = (bounds[256, 0, 2] - screen_z) * press
    state[:, 253:255, 0] = stroke[:, None]
    state[:, 256, 3] -= stroke.astype("f")
    return state
