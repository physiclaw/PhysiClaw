"""Small machined, moulded and printed scene parts. Dimensions are millimetres."""

from collections.abc import Sequence
from importlib import import_module
from typing import Any

import numpy as np
from numpy.typing import NDArray

bpy = import_module("bpy")
tools = import_module("scene_tools")
Array = NDArray[Any]
Point = tuple[float, float, float]


def part(name: str, material: str, kind: str = "MESH") -> Any:
    data = (
        bpy.data.meshes.new(name) if kind == "MESH" else bpy.data.curves.new(name, kind)
    )
    if material:
        data.materials.append(bpy.data.materials[material])
    return tools.object_for(name, data)


def label(
    name: str,
    text: str,
    material: str,
    position: Point,
    size: float,
    angle: Point,
    spacing: float = 1,
    lines: float = 1,
) -> None:
    obj = part(name, material, "FONT")
    obj.location = np.array(position) * 0.001
    obj.rotation_euler = np.radians(angle)
    font = obj.data
    font.body = text
    font.align_x = font.align_y = "CENTER"
    font.size = size * 0.001
    font.space_character = spacing
    font.space_line = lines


def turned(
    name: str,
    material: str,
    position: Point,
    profile: Sequence[tuple[float, float]],
    sides: int = 80,
) -> None:
    obj = part(name, material)
    a = np.arange(sides) * (2 * np.pi / sides)
    rings = [
        np.column_stack((r * np.cos(a), r * np.sin(a), np.full_like(a, z)))
        for r, z in profile
    ]
    tools.loft(obj, rings, solid=False)
    obj.location = np.array(position) * 0.001


class Components:
    """Group blocks and pads into one mesh so they follow one animated part."""

    def __init__(self) -> None:
        self.vertices: list[Array] = []
        self.faces: list[tuple[int, ...]] = []
        self.slots: list[int] = []
        self.count = 0

    def box(
        self,
        x: float,
        y: float,
        z: float,
        w: float,
        d: float,
        h: float,
        slot: int = 0,
        angle: float = 0,
    ) -> None:
        base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w / 2, d / 2]
        if angle:
            c, s = np.cos(angle), np.sin(angle)
            base = base @ np.array([[c, s], [-s, c]])
        self._extrude(base, (x, y, z), h, slot)

    def pad(
        self,
        x: float,
        y: float,
        z: float,
        radius: float,
        h: float,
        slot: int,
        inner: float = 0,
        sides: int = 48,
    ) -> None:
        angle = np.arange(sides) * (2 * np.pi / sides)
        base = np.column_stack((np.cos(angle), np.sin(angle)))
        self._extrude(radius * base, (x, y, z), h, slot, inner / radius)

    def _extrude(
        self, base: Array, center: Point, h: float, slot: int, hole: float = 0
    ) -> None:
        n = len(base)
        start = self.count
        rings = [(1.0, -1), (1.0, 1)]
        if hole:
            rings.extend(((hole, 1), (hole, -1)))
        for scale, side in rings:
            self.vertices.append(
                center + np.column_stack((base * scale, np.full(n, side * h / 2)))
            )
            self.count += n
        begin = len(self.faces)
        if not hole:
            self.faces += [
                tuple(range(start + n - 1, start - 1, -1)),
                tuple(range(start + n, start + 2 * n)),
            ]
        for r in range(4 if hole else 1):
            a, b = start + n * r, start + n * ((r + 1) % 4)
            for i in range(n):
                j = (i + 1) % n
                self.faces.append((a + i, a + j, b + j, b + i))
        self.slots.extend([slot] * (len(self.faces) - begin))

    def build(
        self,
        name: str,
        materials: Sequence[str],
        bevel: float,
        segments: int = 3,
        position: Point | None = None,
        rotation: Point = (0, 0, 0),
    ) -> None:
        obj = part(name, "")
        mesh = obj.data
        for mat in materials:
            mesh.materials.append(bpy.data.materials[mat])
        points = np.vstack(self.vertices)
        center = (
            (points.min(axis=0) + points.max(axis=0)) / 2
            if position is None
            else np.array(position)
        )
        mesh.from_pydata(((points - center) * 0.001).tolist(), [], self.faces)
        mesh.polygons.foreach_set("material_index", np.asarray(self.slots, dtype="i"))
        obj.rotation_euler = np.radians(rotation)
        obj.location = (
            obj.rotation_euler.to_matrix() @ import_module("mathutils").Vector(center)
        ) * 0.001
        if bevel:
            mod = obj.modifiers.new("Edge rounding", "BEVEL")
            mod.width = bevel * 0.001
            mod.segments = segments
            mod.harden_normals = True
