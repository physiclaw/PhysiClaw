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
    gantry(motion.state, motion.bounds, x, y, coupled=motion.time >= 34)


def gantry(
    state: Values,
    bounds: NDArray[np.float64],
    x: Values,
    y: Values,
    coupled: NDArray[np.bool_] | bool = True,
) -> None:
    """Translate the CoreXY stages and couple the pulleys to belt travel."""
    head = group((246, 250), (253, 271), 429)
    state[:, expand(group(139, head)), 1] += x[:, None]
    state[:, expand(group(72, 98, (123, 171), head)), 2] += y[:, None]
    state[:, 334:336, 8] = x[:, None]
    state[:, 334:336, 9] = y[:, None]
    for wheels, travel, radius in [
        ([160], x, 6.37),
        ([164], -x, 7.05),
        ([156], x, 7.05),
        ([169], -x, 6.37),
        ([209, 178, 174, 194], x + y, 7.05),
        ([216, 192, 196, 176], y - x, 7.05),
        ([240], -x - y, 6.37),
        ([243], x - y, 6.37),
    ]:
        angle = np.where(coupled, travel / radius, 0)
        for i in expand(wheels):
            state[:, i, 6] += angle
            state[:, i, 7] = 3

    # Once seated, the set screws orbit the motor shaft with their hub.
    # Preserve their independent tightening turns before the belts engage.
    for wheel in (240, 243):
        angle = state[:, wheel, 6]
        c, s = np.cos(angle) - 1, np.sin(angle)
        state[angle != 0, wheel + 1 : wheel + 3, 7] = 3
        for screw in (wheel + 1, wheel + 2):
            dx, dy, _ = (bounds[screw] - bounds[wheel]).mean(axis=0)
            state[:, screw, 1] += dx * c - dy * s
            state[:, screw, 2] += dx * s + dy * c
            state[:, screw, 6] += angle
