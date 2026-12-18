"""Chapter 01. Follow a physical tap into the first shot of the assembly guide."""

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation import camera, timeline
from hardware.blender.animation.handset import CX, CY, ICON_Y, PREVIEW_H, SCREEN, TOP
from hardware.blender.animation.timing import ease
from hardware.blender.chapters import FPS

Array = NDArray[np.float64]


def tracks(
    time: Array, bounds: Array, assembled: float, closing_view: NDArray[np.float32]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Frame the whole machine first. Keep the camera steady for the stroke."""
    states = _tap(time, bounds, assembled)
    # The first and last views of the whole machine share the same CAD fit.
    start = np.array([*closing_view[9:], *camera.OVERVIEW], dtype=float)
    close = np.array([CX, CY - 2, TOP + 2, 68, 3, 53])
    rails = np.array([*SCREEN, PREVIEW_H, 0, 90])
    # Track the glass through both moves. Hold on the tap and finish with
    # the first frame of chapter 02 exactly filling the camera.
    before, after = np.split(time, [time.searchsorted(8.0)])
    approach = camera.move(start, close, camera.glide(before, 1.2, 6.45), SCREEN)
    zoom = camera.move(close, rails, camera.glide(after, 8.0, time[-1]), SCREEN)
    return camera.views(np.vstack((approach, zoom))), states


def _tap(
    time: Array,
    bounds: Array,
    assembled: float,
) -> timeline.Values:
    """Use seconds for the demonstration and workbench millimetres for the target."""
    state = timeline.poses(np.full_like(time, assembled), bounds)
    approach = ease(time, 4.25, 6.45) - ease(time, 7.42, 8.67)
    # The neutral plunger lies 7.5 mm in front of the workbench origin.
    x = (25 + (CX - 25) * approach).astype("f")
    y = (32 + (ICON_Y - 32) * approach + 7.5).astype("f")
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
    press = ease(time, 164 / FPS, 167 / FPS) - ease(time, 170 / FPS, 174 / FPS)
    stroke = (bounds[256, 0, 2] - TOP) * press
    state[:, 253:255, 0] = stroke[:, None]
    state[:, 256, 3] -= stroke.astype("f")
    return state
