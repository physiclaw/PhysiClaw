"""Build per-frame part tracks on the assembly clock.

Each state row holds a tool stroke (0), XYZ translation (1–3), opacity (4),
growth (5), angle and axis (6–7), and three travel channels (8–10). Belts
and flexible leads use the travel channels to drive their geometry.
Distances are in workbench millimetres and angles are in radians.
"""

import math
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation.timing import ease
from hardware.blender.parts import NAMES

Parts = int | tuple[int, int] | list[int]
Vector = tuple[float, float, float]
Delta = float | Vector
Values = NDArray[np.float32]

PART_COUNT = len(NAMES)


def group(*ids: Parts) -> list[int]:
    """Expand inclusive part ID ranges and preserve first-seen order."""
    out: list[int] = []
    for i in ids:
        if isinstance(i, int):
            out.append(i)
        elif isinstance(i, tuple):
            out += range(i[0], i[1] + 1)
        else:
            out += list(i)
    return list(dict.fromkeys(out))


# Idler bearing details, end caps, decals and connectors follow their parents.
_BEARINGS = {
    156: 448,
    160: 452,
    164: 456,
    169: 460,
    176: 464,
    178: 468,
    192: 472,
    196: 476,
    209: 480,
    216: 484,
}
_EXTRAS = {i: group((j, j + 3)) for i, j in _BEARINGS.items()}
_EXTRAS.update(
    {
        220: [337, 338, 339, 340, 342],
        230: [341],
        253: [336],
        # Rotate the folded tripod base, lens and USB boot with the webcam.
        280: group(281, (349, 375)),
        277: group(278, 279, (345, 348)),
        287: group((288, 309), (383, 409), (412, 422)),
        324: group((325, 328)),
        329: group((330, 333)),
    }
)


def expand(ids: Parts) -> list[int]:
    """Include details that should move with their parent part."""
    return group(*(group(i, _EXTRAS.get(i, [])) for i in group(ids)))


class Motion:
    """Accumulate placements relative to the installed CAD poses."""

    def __init__(self, time: NDArray[np.float64], bounds: NDArray[np.float64]) -> None:
        self.time = time
        self.bounds = bounds
        self.state: Values = np.zeros((len(time), PART_COUNT, 11), np.float32)

    def ramp(self, start: float, end: float) -> Values:
        return ease(self.time, start, end).astype("f")

    def shift(self, ids: Parts, axis: int, offset: float | Values) -> None:
        for i in expand(ids):
            self.state[:, i, axis] += offset

    def move(self, ids: Parts, offset: Delta, start: float, end: float) -> None:
        """Ease an initial offset to zero. A scalar means vertical travel."""
        xyz = offset if isinstance(offset, tuple) else (0, 0, offset)
        for axis, distance in enumerate(xyz, start=1):
            if distance:
                self.shift(ids, axis, distance * (1 - self.ramp(start, end)))

    def spin(
        self, ids: Parts, axis: int, start: float, end: float, turns: float = 1
    ) -> None:
        angle = turns * math.tau * (1 - self.ramp(start, end))
        for i in group(ids):
            self.state[:, i, 7] = axis
            self.state[:, i, 6] += angle

    def quarter_turn(self, ids: Parts, start: float, end: float) -> None:
        """Lock the T-nuts by turning around the axis through their thin faces."""
        for i in group(ids):
            low, high = self.bounds[i]
            self.spin(i, 1 + int(np.argmin(high - low)), start, end, 0.25)

    def add(
        self,
        ids: Parts,
        show: float,
        offset: Delta = 0,
        start: float | None = None,
        end: float | None = None,
        *,
        fade: float = 0.06,
    ) -> None:
        """Fade in each part and optionally move it into place."""
        opacity = self.ramp(show, show + fade)
        for i in expand(ids):
            self.state[:, i, 4] = opacity
        if start is not None and end is not None:
            self.move(ids, offset, start, end)

    def grow(self, ids: Parts, progress: Values | NDArray[np.float64]) -> None:
        """Reveal belts or leads up to the given fraction of their path."""
        for i in group(ids):
            self.state[:, i, 5] = np.clip(progress, 0, 1)
            self.state[:, i, 4] = progress > 0

    def timed(self, points: list[tuple[float, float]]) -> Values:
        """Interpolate a sequence of (time, value) pairs with eased stops."""
        value: float | Values = points[0][1]
        for (start, a), (end, b) in pairwise(points):
            if a != b:
                value = value + (b - a) * self.ramp(start, end)
        assert isinstance(value, np.ndarray)
        return value

    def travel(self, ids: Parts, offset: Vector, when: Vector) -> None:
        """Carry a subassembly horizontally and settle it vertically."""
        depart, arrive, seat = when
        x, y, z = offset
        self.move(ids, (x, y, 0), depart, arrive)
        self.move(ids, z, arrive - 0.03, seat)

    def place_idler(self, part: int, offset: Delta, start: float) -> None:
        # Hold at full opacity for about 12 frames. Only the next fade
        # overlaps the end of the previous insertion.
        self.add(part, start, offset, start + 0.022, start + 0.057, fade=0.007)
