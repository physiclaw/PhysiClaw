"""Shared landmarks for the corner brackets and feet, in workbench millimetres."""

import numpy as np

from hardware.blender.chapters import CORNERS

_frames, _poses = np.asarray(CORNERS.keys).T


def at(frame: int) -> float:
    """Map bracket and foot camera cues to the assembly clock."""
    return float(np.interp(frame, _frames, _poses))


PLATE = (-212, 61, 102)
FOOT = (242, -55, -42)
FLIP = (520, 579)
RETURN = (993, 1055)
