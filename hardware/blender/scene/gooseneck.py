"""Flexible camera arm and its end fittings, in installed world millimetres."""

from collections.abc import Sequence
from importlib import import_module
from math import sqrt, tau
from typing import Any

import numpy as np
from numpy.typing import NDArray

tools = import_module("scene_tools")
# Both fittings point into the tube from their seating planes.
CAMERA_X, BASE_Z = 24.0, 52.56
SLEEVE = 25.0
BLACK = (0.006, 0.0065, 0.008)
NICKEL = (0.18, 0.19, 0.205)
PITCH = 25.4 / 20
TURN = np.arange(192) / 192
Profile = list[tuple[float, float | NDArray[np.float64]]]


def _turn(
    obj: Any, profile: Profile, *, base: bool = False, solid: bool = False
) -> None:
    """Revolve a radial profile along the stud (+X) or bracket (+Z) axis."""
    c, s = np.cos(tau * TURN), np.sin(tau * TURN)
    rings = []
    for depth, r in profile:
        axis = np.full_like(c, depth)
        if base:
            rings.append(np.column_stack((130 + r * c, -25 + r * s, BASE_Z + axis)))
        else:
            rings.append(
                np.column_stack((CAMERA_X + axis, -25 + r * c, 215.56 + r * s))
            )
    tools.loft(obj, rings, solid=solid)


def _finish(
    obj: Any, rgb: tuple[float, float, float], metallic: float, roughness: float
) -> None:
    """Retain the machining grain and opacity link on a private material."""
    mat = obj.active_material.copy()
    mat.name = obj.name + " finish"
    obj.active_material = mat
    mat.diffuse_color = (*rgb, 1)
    nodes = mat.node_tree.nodes
    shader = nodes["Principled BSDF"].inputs
    shader["Base Color"].default_value = (*rgb, 1)
    shader["Metallic"].default_value = metallic
    ramp = nodes["Map Range"].inputs
    ramp["To Min"].default_value = roughness - 0.07
    ramp["To Max"].default_value = roughness + 0.07
    nodes["Bump"].inputs["Strength"].default_value = 0.25


def thread_radius(x: float, turns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Matching 60 degree right-hand 1/4-20 UNC profiles at the seated angle."""
    height = sqrt(3) * PITCH / 2
    u = np.abs(((x - 14) / PITCH - turns) % 1 - 0.5)
    return 3.175 - height * np.clip(2 * u - 1 / 8, 0, 17 / 24)


def _stud() -> Profile:
    """Chamfer the leading thread and relieve the neck at the shoulder."""
    profile: Profile = []
    for x in np.linspace(14, 23.85, 193):
        radius = np.minimum(thread_radius(x, TURN), 2.35 + (x - 14))
        fade = min(1.0, (23.85 - x) / PITCH)
        profile.append((float(x) - CAMERA_X, 2.6 + fade * (radius - 2.6)))
    profile.extend([(0, 2.75), (0.5, 2.75)])
    return profile


def _tube(core: Any, jacket: Any) -> None:
    """The sleeve tangents and both USB tie positions constrain this bend."""
    t = np.linspace(0, 1, 961)
    u = 1 - t
    basis = np.column_stack((u**3, 3 * u**2 * t, 3 * u * t**2, t**3))
    path = basis @ np.array(
        [
            (CAMERA_X + SLEEVE, 215.56),
            (89.3, 215.56),
            (130, 109.64),
            (130, BASE_Z + SLEEVE),
        ]
    )
    tangent = np.gradient(path, axis=0)
    tangent[0], tangent[-1] = (1, 0), (0, -1)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    # Wind the coating at constant pitch along the curved centreline.
    arc = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    angle = tau * np.arange(56) / 56
    seam = (0.5 + 0.5 * np.cos(tau * arc[:, None] / 2.05 - angle)) ** 3
    radius = 5.0 - 0.27 * seam
    c, s = np.cos(angle), np.sin(angle)
    rings = []
    liner = []
    for i, ((x, z), (dx, dz)) in enumerate(zip(path, tangent, strict=True)):
        center = np.array([x, -25, z])
        normal = np.column_stack((-dz * s, c, dx * s))
        rings.append(center + radius[i, :, None] * normal)
        if i % 12 == 0:
            liner.append(center + 4.62 * normal)
    # Slip the two cut ends behind the rolled lips.
    rings.insert(0, rings[0] - (0.2, 0, 0))
    rings.append(rings[-1] - (0, 0, 0.2))
    tools.loft(jacket, rings)
    tools.loft(core, liner[1:-1])
    _finish(jacket, BLACK, 0.42, 0.28)


def build(objects: Sequence[Any]) -> None:
    """Use flush metal inserts in matching black cylindrical ferrules."""
    if len(objects) <= 348 or objects[277] is None:
        return
    _tube(objects[277], objects[345])
    stud, socket = objects[278], objects[279]
    _turn(stud, _stud(), solid=True)
    _finish(stud, NICKEL, 0.91, 0.33)
    # A thin nickel seat is flush with the black sleeve.
    seat = objects[346]
    seat.name = "Arm · Stud seat"
    _turn(seat, [(0, 2.76), (0, 5.08), (0.18, 5.26), (2, 5.26), (2, 2.76)])
    _finish(seat, NICKEL, 0.85, 0.32)
    # Threaded insert on the bracket end. Keep the nut contact at Z=52.56.
    # Match the start of the bracket screw thread, leaving relief for its tip.
    insert: Profile = [(11, 3.32), (5.1, 3.32)]
    for d in np.linspace(4.9, 0.45, 81):
        phase = BASE_Z + d - 43.032
        insert.append(
            (float(d), np.maximum(2.78, thread_radius(14 + phase, TURN) + 0.12))
        )
    insert.extend([(0, 3.6), (0, 5.08), (0.18, 5.26), (12, 5.26)])
    _turn(socket, insert, base=True, solid=True)
    _finish(socket, NICKEL, 0.85, 0.32)
    # A small edge break at the seating face and a rolled lip at the hose.
    sleeve: Profile = [
        (0, 5.29),
        (0, 6.15),
        (0.1, 6.37),
        (0.32, 6.48),
        (SLEEVE - 1.5, 6.48),
        (SLEEVE - 0.65, 6.32),
        (SLEEVE - 0.15, 5.98),
        (SLEEVE, 5.65),
        (SLEEVE, 5.29),
        (SLEEVE - 0.2, 4.72),
        (SLEEVE - 0.5, 4.72),
        (SLEEVE - 0.5, 5.29),
    ]
    for index in (347, 348):
        _turn(objects[index], sleeve, base=index == 348)
        _finish(objects[index], BLACK, 0.55, 0.265)
