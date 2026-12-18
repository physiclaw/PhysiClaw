"""Belt centre lines and PTFE support geometry in workbench millimetres.

The static part meshes and their animated deformations share these paths.
"""

from math import pi
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def lengths(points: Array) -> Array:
    """Cumulative distance at each point, starting at zero."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate((np.zeros(1), np.cumsum(steps)))


def _arc(
    center: tuple[float, float], radius: float, start: float, end: float, count: int
) -> Array:
    a = np.deg2rad(np.linspace(start, end, count))
    return center + radius * np.column_stack((np.cos(a), np.sin(a)))


# CAD belt_routing._clamp_end in the camera's XYZ convention. Keep the two
# 0.8 mm bends in the diagonal channel, visible while threading the clamp.
def _fold() -> Array:
    y = 16.245
    d = 0.8 * np.tan(pi / 8)
    return np.vstack(
        (
            [-19.0125, 15.555],
            _arc((-3.2125, 17.9775), 2.4225, -90, 90, 19),
            _arc((-5.437258 - d, 19.6), 0.8, 90, 135, 7),
            _arc((-10.917742 + d, y + 0.8), 0.8, -45, -90, 7),
            [-20, y],
        )
    )


_TAIL = _fold()
TAIL_LENGTH = np.linalg.norm(np.diff(_TAIL, axis=0), axis=1).sum()
# Fixed counts per wrap let the path change shape without changing topology.
_WRAPS = (31, 61, 31, 62, 61, 30, 31)
BELT_POINTS = 2 * len(_TAIL) + 2 + sum(_WRAPS)


def route(upper: bool, x: float, y: float, motor: float) -> Array:
    """Trace one GT2 belt at a given carriage travel and motor offset.

    Keep the toothed face on the motor and the back on smooth idlers.
    """
    mirror = -1 if upper else 1
    z = 93.75 if upper else 84.75
    fold_z = 94.65 if upper else 85.1
    # Motor B is a reflection of A. X travel is signed in world coordinates.
    x *= mirror
    wheels = np.array(
        [
            [-20 + x, 16.245 + y],
            [-92.1, 10.1 + y],
            [-105, -137.5],
            [-105, 118.5],
            [-47.5 + motor * mirror, 130.5],
            [-105, 142.5],
            [105, 142.5],
            [105, 23 + y],
            [20 + x, 16.245 + y],
        ]
    )
    # Signed radii choose the external or internal common tangent.
    radius = (20 / pi + 0.69) * np.array([0, 1, -1, -1, 1, -1, -1, -1, 0])
    d = np.diff(wheels, axis=0)
    direction = np.arctan2(d[:, 1], d[:, 0]) - np.arcsin(
        np.diff(radius) / np.linalg.norm(d, axis=1)
    )
    samples = []
    for i, count in enumerate(_WRAPS, 1):
        sign = np.sign(radius[i])
        sweep = sign * ((sign * (direction[i] - direction[i - 1])) % (2 * pi))
        step = sweep / count
        angle = direction[i - 1] + step * (np.arange(count) + 0.5)
        # Midpoints of adjacent tangents, as in the CAD wrap polygon.
        samples.append(
            wheels[i]
            + radius[i]
            / np.cos(0.5 * step)
            * np.column_stack((np.sin(angle), -np.cos(angle)))
        )
    path = np.empty((BELT_POINTS, 3))
    path[:, 2] = z
    n = len(_TAIL)
    path[:n, :2] = _TAIL + (x, y)
    path[-n:, :2] = _TAIL[::-1] * (-1, 1) + (x, y)
    path[:n, 2] = path[-n:, 2] = fold_z
    path[n + 1 : -n - 1, :2] = np.concatenate(samples)
    path[n, :2] = path[[n - 1, n + 1], :2].mean(axis=0)
    path[-n - 1, :2] = path[[-n - 2, -n], :2].mean(axis=0)
    path[:, 0] *= mirror
    return path


TUBE_LENGTH = 253.47329
CARRIAGE = np.array([0.0, 10.5])
HOLDER = np.array([-65.0, 177.0])


def sections(spine: Array, s: Array) -> tuple[Array, Array]:
    """Return centre and forward tangent for each station along the tube."""
    along = lengths(spine)
    center = np.column_stack([np.interp(s, along, v) for v in spine.T])
    tangent = np.gradient(spine, axis=0)
    tangent[[0, -1], 0] = 0
    tangent = np.column_stack([np.interp(s, along, v) for v in tangent.T])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    return center, tangent


def stock_path() -> Array:
    """Original two-cubic PTFE path in the vertical plane through its sockets."""
    width = np.linalg.norm(HOLDER - CARRIAGE)
    t = np.linspace(0, 1, 257)
    u = 1 - t
    basis = np.column_stack((u**3, 3 * t * u**2, 3 * t**2 * u, t**3))
    controls = np.column_stack(
        (
            [0, 0, 0.25669794, 0.5, 0.75749932, 1, 1],
            [0, 67.62353, 53.20947, 53.73225, 54.28544, 71.56970, 0],
        )
    )
    x, height = np.vstack((basis @ controls[:4], basis[1:] @ controls[3:])).T
    return np.column_stack((width * x, 98 - 11.5 * x + height))


def arch(station: Array, offset: Array, lift: float = 0) -> tuple[Array, Array, Array]:
    """A constant-length half ellipse with vertical tangents at both sockets."""
    chord = HOLDER - CARRIAGE - offset
    width = np.linalg.norm(chord)
    direction = chord / width
    theta = np.linspace(0, pi, 513)
    x = (1 - np.cos(theta)) / 2
    baseline = 98 + lift - (11.5 + lift) * x
    path = np.column_stack((width * x, baseline))
    arch = np.sin(theta)
    lo, hi = 0.0, TUBE_LENGTH / 2
    for _ in range(24):
        rise = (lo + hi) * 0.5
        path[:, 1] = baseline + rise * arch
        if lengths(path)[-1] < TUBE_LENGTH:
            lo = rise
        else:
            hi = rise
    point, tangent = sections(path, station)
    xy = CARRIAGE + offset + point[:, :1] * direction
    center = np.column_stack((xy, point[:, 1]))
    normal = np.column_stack((-tangent[:, 1:] * direction, tangent[:, 0]))
    across = np.array([-direction[1], direction[0], 0.0])
    return center, normal, across
