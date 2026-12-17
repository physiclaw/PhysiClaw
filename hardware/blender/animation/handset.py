"""iPhone 16 Pro Max body for the opening shot, in workbench millimetres."""

from collections.abc import Sequence
from importlib import import_module
from math import tau
from typing import Any

import numpy as np

# The earpiece faces +Y. The left buttons clear the tall locating fence.
# Dimensions follow Apple's iPhone 16 Pro Max dimensional drawing, sheet 1.
CX, CY = -2.5, -17.15
WIDTH, HEIGHT, DEPTH = 77.58, 163.03, 8.25
SCREEN_W, SCREEN_H, SCREEN_R = 72.86, 158.31, 11.0
BED = 25.0
BACK = BED + 4.28
TOP = BACK + DEPTH
UPPER, LOWER = CY + HEIGHT / 2, CY - HEIGHT / 2


def build() -> None:
    """Seat the handset on a levelling pad. The active panel is added at TOP."""
    bpy = import_module("bpy")
    tools = import_module("scene_tools")

    titanium = tools.material(
        "iPhone · Natural titanium", (0.42, 0.39, 0.35), 0.88, 0.34
    )
    satin = tools.material("iPhone · Frosted back", (0.30, 0.28, 0.25), 0.24, 0.41)
    edge = tools.material("iPhone · Polished rim", (0.54, 0.50, 0.44), 0.94, 0.22)
    black = tools.material("iPhone · Black ceramic", (0.004, 0.005, 0.008), 0.07, 0.17)
    dark = tools.material("iPhone · Port lining", (0.005, 0.005, 0.006), 0.0, 0.69)
    optic = tools.material("iPhone · Coated lens", (0.009, 0.016, 0.032), 0.32, 0.12)
    ivory = tools.material("iPhone · Flash diffuser", (0.70, 0.63, 0.51), 0.0, 0.38)

    def part(
        name: str,
        material: Any,
        center: tuple[float, float, float],
        width: float,
        height: float,
        profile: Sequence[tuple[float, float]],
        face: str = "top",
        radius: float | None = None,
    ) -> None:
        """Loft rounded rectangles from pairs of axial depth and edge inset."""
        radius = radius or min(width, height) / 2
        n = 160 if radius > 9 else 48
        a = tau * (np.arange(n) + 0.5) / n
        c, s = np.cos(a), np.sin(a)
        rings = []
        for depth, inset in profile:
            u = np.sign(c) * (width / 2 - radius) + (radius - inset) * c
            v = np.sign(s) * (height / 2 - radius) + (radius - inset) * s
            w = np.full_like(c, depth)
            if face == "lower":
                u, v, w = u, -w, v
            elif face == "right":
                u, v, w = w, u, v
            elif face == "left":
                u, v, w = -w, -u, v
            rings.append(center + np.column_stack((u, v, w)))
        mesh = bpy.data.meshes.new("iPhone · " + name)
        mesh.materials.append(material)
        tools.loft(tools.object_for(mesh.name, mesh), rings)

    # The titanium band rolls into the glass on both sides. Leave 30 µm
    # above the black mask for the animated display.
    body = CX, CY, BACK
    part(
        "Frame",
        titanium,
        body,
        WIDTH,
        HEIGHT,
        [
            (0.59, 1.0),
            (0.72, 0.60),
            (1.05, 0.24),
            (1.53, 0.04),
            (2.29, 0),
            (5.96, 0),
            (6.72, 0.04),
            (7.20, 0.24),
            (7.53, 0.60),
            (7.66, 1.0),
        ],
        radius=13.75,
    )
    part(
        "Back glass",
        satin,
        body,
        WIDTH,
        HEIGHT,
        [(0, 2.41), (0.17, 1.54), (0.61, 1.0)],
        radius=13.75,
    )
    part(
        "Cover glass",
        black,
        body,
        WIDTH,
        HEIGHT,
        [
            (7.60, 1.0),
            (7.84, 1.12),
            (8.02, 1.37),
            (8.17, 1.83),
            (8.22, 2.32),
        ],
        radius=13.75,
    )
    part(
        "Earpiece",
        dark,
        (CX, UPPER - 1.44, TOP),
        14.02,
        0.45,
        [(-0.42, 0), (-0.09, 0.04)],
    )

    mid = BACK + 4.12
    for name, offset, length, side in (
        ("Action", 34.08, 6.90, "left"),
        ("Volume up", 48.23, 11.2, "left"),
        ("Volume down", 62.43, 11.2, "left"),
        ("Side button", 55.33, 17.7, "right"),
        ("Camera control", 111.62, 17.1, "right"),
    ):
        pos = CX + (WIDTH / 2 if side == "right" else -WIDTH / 2), UPPER - offset, mid
        shutter = name == "Camera control"
        h = 3.03 if shutter else 2.66
        part(
            name + " seat",
            dark,
            pos,
            length + 0.34,
            h + 0.34,
            [(-0.04, 0), (0.025, 0.06)],
            side,
        )
        profile = (
            [(0, 0), (0.05, 0.04)] if shutter else [(0, 0), (0.35, 0), (0.45, 0.12)]
        )
        part(name, black if shutter else titanium, pos, length, h, profile, side)

    # Lower edge in the foreground. The four mic ports and six speaker
    # ports have different spacing from the two fasteners.
    port = CX, LOWER, mid
    part("USB-C rim", edge, port, 9.53, 3.40, [(-0.04, 0), (0.065, 0.15)], "lower")
    part("USB-C opening", dark, port, 9.1, 3.01, [(0.04, 0), (0.08, 0)], "lower")
    part("USB-C tongue", satin, port, 6.6, 0.51, [(0.06, 0), (0.10, 0.06)], "lower")
    for offset in (-6.93, 6.93):
        screw = CX + offset, LOWER, mid
        part(
            "Pentalobe screw",
            edge,
            screw,
            1.50,
            1.50,
            [(-0.01, 0), (0.04, 0.05)],
            "lower",
        )
        part("Recess", dark, screw, 0.68, 0.68, [(0.03, 0), (0.06, 0.02)], "lower")
    for start, count in ((20.11, 4), (50.70, 6)):
        for j in range(count):
            x = CX - WIDTH / 2 + start + 2.255 * j
            part(
                "Grille",
                dark,
                (x, LOWER, mid),
                1.35,
                1.35,
                [(-0.02, 0), (0.03, 0.055)],
                "lower",
            )

    # Three raised optics rest on the honeycomb at the top-right as seen
    # from the front. Leave 2 µm at both support surfaces to avoid z-fighting.
    right = CX + WIDTH / 2
    part(
        "Camera plateau",
        satin,
        (right - 23.13, UPPER - 23.79, BACK),
        44.18,
        45.5,
        [(-2.05, 3.66), (-1.93, 2.88), (-0.44, 1.74), (0.03, 0)],
        radius=13.3,
    )
    for x, y in ((14.17, 14.17), (14.17, 33.41), (32.16, 23.79)):
        lens = right - x, UPPER - y, BED
        part("Lens ring", edge, lens, 16.2, 16.2, [(0.05, 0.21), (0.24, 0), (2.25, 0)])
        part("Lens glass", optic, lens, 14.9, 14.9, [(0.002, 0.10), (0.09, 0)])
    part(
        "Flash",
        ivory,
        (right - 32.16, UPPER - 10.22, BACK),
        6.92,
        6.92,
        [(-2.15, 0.08), (-2, 0)],
    )
    part(
        "Levelling pad",
        dark,
        (CX, -60, BED),
        64,
        60,
        [(0.002, 0.25), (0.3, 0), (3.98, 0), (4.279, 0.25)],
        radius=4,
    )
