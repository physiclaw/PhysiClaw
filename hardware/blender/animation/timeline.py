"""Compose assembly motion on the continuous clock shared by chapters 02–23."""

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation import timing
from hardware.blender.animation.motion import finishing, frame
from hardware.blender.animation.motion import gantry as gantry_motion
from hardware.blender.animation.motion.tracks import (
    PART_COUNT,
    Motion,
    Values,
    expand,
    group,
)

__all__ = ["PART_COUNT", "Values", "gantry", "poses"]


def poses(time: NDArray[np.float64], bounds: NDArray[np.float64]) -> Values:
    """Return a (frames, parts, channels) array for any slice of the assembly.

    Each placement contributes an offset from the installed pose. Evaluate
    all stages even for a single chapter so earlier and later moves still
    position the loose hardware correctly at a cut.
    """
    motion = Motion(time, bounds)
    frame.rails(motion)
    frame.corners(motion)
    frame.rear_idlers(motion)
    frame.front_idlers(motion)
    frame.motors(motion)

    gantry_motion.y_rails(motion)
    gantry_motion.crossbeam(motion)
    gantry_motion.x_rail(motion)
    gantry_motion.idlers(motion)
    gantry_motion.belts(motion)
    gantry_motion.stylus(motion)

    finishing.phone_bed(motion)
    finishing.controller(motion)
    finishing.tube_holder(motion)
    finishing.solenoid_leads(motion)
    finishing.wiring(motion)
    finishing.webcam(motion)

    _travel_checks(motion)
    if np.any(time >= 18.97):
        timing.adjust(time, motion.state)
    return motion.state


def _travel_checks(motion: Motion) -> None:
    """Superimpose carriage and wheel travel on the assembly movements."""
    # The gantry stays centered after the belt checks.
    x = motion.timed(
        [
            (26.99, 0),
            (27.115, -50),
            (27.29, 50),
            (27.415, 0),
            (35.277, 0),
            (35.431, -50),
            (35.695, 50),
            (35.901, 0),
        ]
    )
    y = motion.timed(
        [
            (25.035, 0),
            (25.19, -77),
            (25.55, 68),
            (25.862, 0),
            (27.61, 0),
            (27.69, 70),
            (27.814, -74),
            (27.905, 0),
            (35.274, 0),
            (35.436, 68),
            (35.69, -78),
            (35.904, 0),
        ]
    )
    # Show the support flex once before binding the leads.
    check = motion.ramp(50.308, 50.362) - motion.ramp(50.375, 50.422)
    motion.state[:, 323, 8] = 19 * check
    motion.state[:, 323, 9] = -25 * check
    x += motion.state[:, 323, 8]
    y += motion.state[:, 323, 9]
    # Before wrapping, the loose leads travel with the assembly.
    motion.shift((426, 428), 1, x)
    motion.shift((426, 428), 2, y)
    # Spin the free wheels before the belts couple them to gantry travel.
    free_spin = np.pi * 4 * (1 - motion.ramp(12.63, 12.945))
    for wheel in (174, 176, 178, 192, 194, 196, 209, 216):
        for i in expand(wheel):
            motion.state[:, i, 6] = free_spin
            motion.state[:, i, 7] = 3
    gantry(motion.state, x, y, motion.time >= 34)


def gantry(
    state: Values, x: Values, y: Values, coupled: NDArray[np.bool_] | bool = True
) -> None:
    """Translate the CoreXY stages and couple the pulleys to belt travel."""
    head = group((246, 250), (253, 271), 429)
    state[:, expand(group(139, head)), 1] += x[:, None]
    state[:, expand(group(72, 98, (123, 171), head)), 2] += y[:, None]
    state[:, 334:336, 8] = x[:, None]
    state[:, 334:336, 9] = y[:, None]
    for wheel, phase in [
        (160, x),
        (164, -x),
        (156, x),
        (169, -x),
        (209, x + y),
        (178, x + y),
        (174, x + y),
        (194, x + y),
        (216, y - x),
        (192, y - x),
        (196, y - x),
        (176, y - x),
        (240, -x - y),
        (243, x - y),
    ]:
        for i in expand(wheel):
            state[:, i, 6] += np.where(
                coupled, phase / (6.37 if wheel in (240, 243, 160, 169) else 7.05), 0
            )
            state[:, i, 7] = 3
