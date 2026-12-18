"""Camera cues for chapters 02–23 on the continuous assembly clock.

Targets and heights use workbench millimetres. Angles use degrees. An anchor
keeps the point of contact on screen during the move out of a shot.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

Vector = tuple[float, float, float]


class Keyframe(NamedTuple):
    time: float
    pose: NDArray[np.float64]
    anchor: Vector | None


class Overview(NamedTuple):
    start: float
    end: float
    fit: float
    anchor: Vector | None


class ShotList:
    """Collect fixed views and defer wide framing until CAD bounds are available."""

    def __init__(self) -> None:
        self.keys: list[Keyframe] = []
        self.overviews: list[Overview] = []

    def view(
        self,
        start: float,
        center: Vector | NDArray[np.float64],
        height: float,
        azimuth: float,
        elevation: float,
        end: float | None = None,
        *,
        roll: float = 0,
        anchor: Vector | None = None,
    ) -> None:
        """Hold this pose until end, or glide through it if end is omitted."""
        pose = np.array([*center, height, azimuth, elevation, roll], float)
        self.keys.append(Keyframe(start, pose, anchor))
        if end is not None:
            self.keys.append(Keyframe(end, pose, anchor))

    def wide(
        self,
        start: float,
        end: float,
        *,
        fit: float | None = None,
        anchor: Vector | None = None,
    ) -> None:
        """Frame parts visible at fit time, including those due to fade in."""
        if fit is None:
            fit = (start + end) / 2
        self.overviews.append(Overview(start, end, fit, anchor))
