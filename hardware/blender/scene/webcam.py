"""UGREEN CM831 in the assembly film, with the monitor base folded for tripod use.

The installed stud points along -X. The lens looks down (-Z), with the long
edge of the imager along Y. All profiles below are in installed world mm.
"""

from collections.abc import Sequence
from math import pi, tau
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender.parts import CAMERA_LEAD
from hardware.blender.scene import gooseneck, tools
from hardware.blender.scene.api import bpy

Array = NDArray[np.float64]
Profile = Sequence[tuple[float, float]]
# The folded base occupies the space between the shell and the X=24 seat.
X, Y, Z = -5.5, -25.0, 215.56
ANGLE = np.arange(128) * (tau / 128)
C, S = np.cos(ANGLE), np.sin(ANGLE)


def _part(obj: Any, mat: Any, rings: list[Array], *, solid: bool = True) -> None:
    # Some of the CAD microphone and hinge instances share mesh data.
    obj.data = bpy.data.meshes.new(obj.name)
    obj.data.materials.append(mat)
    tools.loft(obj, rings, solid=solid)


def _disc(
    obj: Any, mat: Any, profile: Profile, y: float = Y, *, hollow: bool = False
) -> None:
    rings = [
        np.column_stack((X + r * C, y + r * S, np.full_like(C, z))) for z, r in profile
    ]
    _part(obj, mat, rings, solid=not hollow)


def _panel(z: float, inset: float) -> Array:
    # Bow the short ends while keeping the two long edges straight.
    t = np.linspace(-1, 1, 49)
    x = (13 - inset) * t
    y = 41 - inset - 3.5 * t**2 - 0.9 * t**12
    return np.column_stack((X + np.r_[-x, x], Y + np.r_[y, -y], np.full(2 * len(t), z)))


def _lettering(
    obj: Any, mat: Any, text: str, center: tuple[float, float, float], width: float
) -> None:
    """Bake the product markings as geometry so the saved scene needs no fonts."""
    font = bpy.data.curves.new(text, "FONT")
    font.body = text
    font.align_x = "CENTER"
    font.align_y = "CENTER"
    font.offset = 0.018
    label = tools.object_for(text, font)
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(label.evaluated_get(graph), depsgraph=graph)
    bpy.data.objects.remove(label, do_unlink=True)
    bpy.data.curves.remove(font)
    points = np.array([v.co for v in mesh.vertices])
    scale = width / np.ptp(points[:, 0])
    for v, (u, w, _) in zip(mesh.vertices, points, strict=True):
        v.co = (np.array(center) - scale * np.array([w, u, 0])) * 0.001
    mesh.transform(obj.matrix_world.inverted())
    mesh.materials.append(mat)
    obj.name = "Webcam · " + text
    obj.data = mesh


def _face(objects: Sequence[Any], shell: Any, edge: Any, black: Any) -> None:
    # Half-round back, fine reveal at the shell join and a narrow satin lip.
    body = [
        _panel(203.3, 0.35),
        _panel(203.7, 0),
        _panel(205.7, 0),
        _panel(205.84, 0.13),
        _panel(206.04, 0),
    ]
    for t in np.linspace(0, pi / 2, 20):
        body.append(_panel(216.06 + 12 * np.sin(t), 12 * (1 - np.cos(t))))
    _part(objects[280], shell, body)
    _part(
        objects[349],
        edge,
        [
            _panel(202.87, 0.65),
            _panel(202.98, 0.36),
            _panel(203.37, 0.23),
            _panel(203.54, 0.32),
        ],
    )
    _part(
        objects[350],
        black,
        [_panel(202.72, 1.56), _panel(202.8, 1.42), _panel(203, 1.39)],
    )
    # Keep the bevel from bending reflections across the flat window.
    objects[350].data.set_sharp_from_angle(angle=pi / 8)
    ink = tools.material("CM831 · Printed silver", (0.054, 0.055, 0.06), 0.22, 0.48)
    _lettering(objects[363], ink, "UHD 4K", (X, Y + 21, 202.69), 9.0)
    mesh = tools.material("CM831 · Microphone mesh", (0.003, 0.003, 0.004), 0.04, 0.76)
    for i, y in ((357, Y - 31), (360, Y + 31)):
        _disc(
            objects[i],
            black,
            [
                (202.49, 0.81),
                (202.62, 0.99),
                (202.78, 0.99),
                (202.78, 0.69),
                (202.49, 0.69),
            ],
            y,
            hollow=True,
        )
        _disc(objects[i + 1], mesh, [(202.66, 0.72), (202.76, 0.72)], y)


def _optics(objects: Sequence[Any], black: Any) -> None:
    # The optical window spans about a fifth of the 82 mm face. Keep its
    # concentric ridges just proud of the glossy panel at Z = 202.72 mm.
    barrel = tools.material("CM831 · Lens surround", (0.025, 0.025, 0.029), 0.62, 0.35)
    _disc(
        objects[351],
        barrel,
        [
            (202.22, 8.28),
            (202.38, 8.45),
            (202.8, 8.45),
            (202.8, 8.06),
            (202.22, 8.06),
        ],
        hollow=True,
    )
    _disc(
        objects[352],
        black,
        [(202.28, 8.06), (202.8, 8.06), (202.8, 7.88), (202.28, 7.88)],
        hollow=True,
    )
    grooves = [
        (202.23 + 0.13 * (j % 2), r) for j, r in enumerate(np.linspace(3.25, 7.88, 13))
    ]
    _disc(
        objects[353],
        barrel,
        [*grooves, (202.8, 7.88), (202.8, 3.25)],
        hollow=True,
    )
    objects[353].data.set_sharp_from_angle(angle=pi / 8)
    glass = tools.material(
        "CM831 · Blue violet coating", (0.008, 0.0085, 0.016), 0.64, 0.16
    )
    _disc(
        objects[354],
        glass,
        [
            (202.15, 2.68),
            (202.23, 3.25),
            (202.8, 3.25),
            (202.8, 2.45),
            (202.19, 2.45),
        ],
        hollow=True,
    )
    _disc(
        objects[355],
        black,
        [(202.19, 2.45), (202.8, 2.45), (202.8, 1.75), (202.41, 1.75)],
        hollow=True,
    )
    _disc(
        objects[356],
        tools.material("CM831 · IR filter", (0.003, 0.011, 0.014), 0.62, 0.12),
        [(202.41, 1.75), (202.8, 1.75), (202.8, 1.19), (202.51, 1.19)],
        hollow=True,
    )
    pupil = tools.material("CM831 · Lens glass", (0.001, 0.002, 0.005), 0.16, 0.06)
    _disc(
        objects[281],
        pupil,
        [(202.04 + 0.47 * t * t, 1.19 * t) for t in np.linspace(0.02, 1, 18)]
        + [(202.8, 1.19)],
    )


def _base(objects: Sequence[Any], shell: Any, edge: Any, black: Any) -> None:
    def ring(x: float, radius: float | Array) -> Array:
        return np.column_stack((np.full_like(C, x), Y + radius * C, Z + radius * S))

    # Rounded rectangular plates with a shared opening for the socket barrel.
    radius = ((C / 19.7) ** 6 + (S / 16.5) ** 6) ** (-1 / 6)

    def plate(obj: Any, mat: Any, a: float, b: float, inset: float) -> None:
        r = radius - inset
        _part(
            obj,
            mat,
            [
                ring(a, r - 0.48),
                ring(a + 0.43, r),
                ring(b - 0.43, r),
                ring(b, r - 0.48),
                ring(b, r - 0.78),
                ring(b, 5.32),
                ring(a, 5.32),
            ],
            solid=False,
        )

    # The swivel is concentric with the threaded insert. The collar of
    # the arm bears on the rubber foot and the insert at X=24.
    objects[359].name = "Webcam · Tilt pivot"
    _part(
        objects[359],
        black,
        [
            ring(x, r)
            for x, r in [
                (6.9, 5.2),
                (7.5, 6.45),
                (8.4, 6.45),
                (8.55, 5.6),
                (10.1, 5.6),
                (10.4, 6.6),
                (11.5, 6.6),
            ]
        ],
    )
    plate(objects[364], shell, 11.1, 15.9, 0)
    plate(objects[365], black, 15.9, 18.1, 0.5)
    plate(objects[366], shell, 18.1, 22.9, 0.18)
    rubber = tools.material("CM831 · Tripod pad", (0.009, 0.011, 0.013), 0.0, 0.67)
    plate(objects[367], rubber, 22.9, 23.98, 3.1)
    socket = tools.material("CM831 · Tripod insert", (0.21, 0.157, 0.086), 0.79, 0.32)
    insert = [
        ring(11.3, 5.38),
        ring(23.78, 5.38),
        ring(24, 5.11),
        ring(24, 3.68),
        ring(23.52, 3.28),
    ]
    turns = np.asarray(ANGLE / tau, dtype=np.float64)
    for x in np.linspace(23.45, 12.7, 200):
        radius = gooseneck.thread_radius(x, turns) + 0.11
        insert.append(ring(x, np.maximum(2.73, radius)))
    _part(objects[368], socket, insert)

    # Folded jaw and branded front edge.
    def lip(z: float, d: float) -> Array:
        x = (6.3 - d) * C
        y = (6.3 - d) * S + np.where(S >= 0, 13.35, -13.35)
        return np.column_stack((17.03 + x, Y + y, np.full_like(x, z)))

    _part(
        objects[369],
        shell,
        [
            lip(197.6, 0.5),
            lip(197.87, 0.11),
            lip(198.22, 0),
            lip(201.58, 0),
            lip(201.87, 0.4),
        ],
    )
    _part(objects[370], edge, [lip(197.52, 0.61), lip(197.7, 0.42)])
    _lettering(objects[362], black, "UGREEN", (17.03, Y, 197.46), 13.4)


def build(objects: Sequence[Any]) -> None:
    """Replace the generic CAD surfaces without altering the arm's seating plane."""
    shell = bpy.data.materials["Camera  |  Gunmetal satin"]
    edge = tools.material("CM831 · Satin trim", (0.029, 0.029, 0.034), 0.61, 0.36)
    black = tools.material("CM831 · Faceplate", (0.0015, 0.0015, 0.002), 0, 0.13)
    shader = black.node_tree.nodes["Principled BSDF"]
    shader.inputs["Specular IOR Level"].default_value = 0.16
    _face(objects, shell, edge, black)
    _optics(objects, black)
    _base(objects, shell, edge, black)
    # The strain relief moves with the shell. Blend the lead back into
    # its original path before either of the two ties on the arm.
    for boot in objects[371:376]:
        boot.location.x = X * 0.001
    bpy.context.view_layer.update()
    if (cable := objects[CAMERA_LEAD]) is not None:
        for point, weight in zip(
            cable.data.splines[0].bezier_points, (1, 1, 0.92, 0.45), strict=False
        ):
            point.co.x += (X - 11) * 0.001 * weight
