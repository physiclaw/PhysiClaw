"""Bend the PTFE support and spiral wrap together and cinch the holder tie."""

from collections.abc import Iterable
from math import pi
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender import paths
from hardware.blender.animation.timing import ease
from hardware.blender.scene import tools
from hardware.blender.scene.api import bmesh, bpy

Array = NDArray[Any]

SUPPORT = 323
WRAP = 425
TIE_START = 50.801


def bend_bundle(points: Array, offset: Array | None = None) -> Array:
    """Transport a CAD ribbon or Bézier controls without twisting the bundle."""
    v = points.reshape(-1, 3)
    chord = paths.HOLDER - paths.CARRIAGE
    width = np.linalg.norm(chord)
    direction = chord / width
    along = (v[:, :2] - paths.CARRIAGE) @ direction
    across = (v[:, :2] - paths.CARRIAGE) @ np.array([-direction[1], direction[0]])

    spine = paths.stock_path()
    # Start with polar angle, then project along the nearest path tangent.
    h = v[:, 2] - 98 + 11.5 * ease(along / width, 0, 1)
    s = np.arctan2(np.maximum(h, 0), width * 0.5 - along) * paths.TUBE_LENGTH / pi
    planar = np.column_stack((along, v[:, 2]))
    for _ in range(4):
        center, tangent = paths.sections(spine, s)
        s += ((planar - center) * tangent).sum(axis=1)
        np.clip(s, 0, paths.TUBE_LENGTH, out=s)
    center, tangent = paths.sections(spine, s)
    radial = ((planar - center) * tangent[:, ::-1] * [-1, 1]).sum(axis=1)
    curve, normal, side = paths.arch(s, np.zeros(2) if offset is None else offset)
    bent: Array = curve + radial[:, None] * normal + across[:, None] * side
    return bent.reshape(points.shape)


def travel_samples(travel: Array) -> Iterable[tuple[Array, Array]]:
    """Share bend samples along one straight move and its return."""
    start = travel[0]
    delta = travel - start
    extent = delta[np.argmax(np.linalg.norm(delta, axis=1))]
    if not extent.any():
        if start.any():
            yield start, np.ones(len(travel))
        return
    phase = delta @ extent / (extent @ extent)
    steps = max(5, int(np.ceil(np.linalg.norm(extent) / 8)))
    for k in range(steps + 1):
        offset = start + extent * k / steps
        weight = np.maximum(0, 1 - np.abs(phase * steps - k))
        if offset.any() and weight.any():
            yield offset, weight


def _tube(obj: Any, travel: Array, lift: Array) -> None:
    """Sweep the 4/2 mm tube with evenly spaced rings so the crown bends smoothly."""
    rings, sides = 193, 32
    station = np.linspace(0, paths.TUBE_LENGTH, rings)
    angle = np.arange(sides) * (2 * pi / sides)
    m = np.asarray(obj.matrix_world)

    def tube_mesh(offset: Array, raise_end: float = 0) -> Array:
        center, normal, side = paths.arch(station, offset, raise_end)
        unit = normal[:, None] * np.cos(angle)[:, None] + side * np.sin(angle)[:, None]
        outer = center[:, None] + 2 * unit
        inner = center[:, None] + unit
        verts = np.vstack((outer, inner[::-1])).reshape(-1, 3)
        return np.asarray((verts * 0.001 - m[:3, 3]) @ m[:3, :3])

    # Outer wall, end annulus, inner wall, and the annulus at the carriage.
    a = np.arange(2 * rings * sides).reshape(-1, sides)
    b = np.roll(a, -1, axis=0)
    faces = np.stack((a, b, np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)), axis=2)
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata(tube_mesh(np.zeros(2)).tolist(), [], faces.reshape(-1, 4).tolist())
    smooth = np.ones(a.shape, dtype=bool)
    smooth[[rings - 1, -1]] = False
    mesh.polygons.foreach_set("use_smooth", smooth.ravel())
    mesh.update()
    if not travel.any() and not lift.any():
        return
    obj.shape_key_add(name="Neutral")

    def pose(name: str, verts: Array, weight: Array) -> None:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", verts.astype("f").ravel())
        tools.animate(key, "value", weight)

    if lift.any():
        pose("Free end", tube_mesh(np.zeros(2), 26), lift)
    for k, (offset, weight) in enumerate(travel_samples(travel), 1):
        pose(f"Travel {k:+d}", tube_mesh(offset), weight)


def _sweep(obj: Any, progress: Array) -> None:
    """Trim the spiral ribbon or tie at its leading edge."""
    if np.all(progress == 1):
        return
    # The spiral wraps and tie use eight vertices per cross section.
    arc = np.linspace(0, 1, len(obj.data.vertices) // 8)
    vg = obj.vertex_groups.new(name="Arc length")
    for i, s in enumerate(arc):
        vg.add(list(range(8 * i, 8 * i + 8)), float(1 - 0.9999 * s), "REPLACE")
    mod = obj.modifiers.new("Follow cable", "MASK")
    mod.vertex_group = vg.name
    mod.use_smooth = True
    tools.animate(mod, "threshold", 1 - progress)


def _tie(times: Array) -> None:
    """Loop the strain relief around the holder and all three exiting leads."""
    # Follow the holder's flat back, rounded shoulders and row of leads.
    path = np.array(
        [
            [-56.5, 177],
            [-56.5, 175.2],
            [-59.55, 171.95],
            [-70.45, 171.95],
            [-73.5, 175.2],
            [-73.5, 178.91],
            [-66.65, 182.58],
            [-63.35, 182.58],
            [-56.5, 178.91],
            [-56.5, 177],
        ]
    )
    for _ in range(3):
        delta = np.diff(path, axis=0) * 0.12
        path = np.vstack(
            (
                path[0],
                np.stack((path[:-1] + delta, path[1:] - delta), axis=1).reshape(-1, 2),
                path[-1],
            )
        )
    center = np.column_stack((path, np.full(len(path), 81.0)))
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(np.gradient(center, axis=0), up)
    side /= np.linalg.norm(side, axis=1)[:, None]
    profile = np.array(
        [
            [0.3, -1.1],
            [0.3, 1.1],
            [0.21, 1.2],
            [-0.21, 1.2],
            [-0.3, 1.1],
            [-0.3, -1.1],
            [-0.21, -1.2],
            [0.21, -1.2],
        ]
    )
    verts = (
        center[:, None]
        + profile[None, :, 0, None] * side[:, None]
        + profile[None, :, 1, None] * up
    )
    faces = []
    for k in range(0, 8 * (len(path) - 1), 8):
        for i in range(8):
            a, b = k + i, k + (i + 1) % 8
            faces.append((a, a + 8, b + 8, b))
    mesh = bpy.data.meshes.new("Tube holder tie")
    mesh.from_pydata((verts.reshape(-1, 3) * 0.001).tolist(), [], faces)
    mat = bpy.data.materials["Harness • Heat shrink"]
    mesh.materials.append(mat)
    mesh.update()
    tie = tools.object_for(mesh.name, mesh)
    progress = ease(times, TIE_START, 50.843)
    _sweep(tie, progress)
    tools.visibility(tie, progress <= 0)
    # Cinch the loop about the buckle after the tip returns to it.
    tie.shape_key_add(name="Snug")
    key = tie.shape_key_add(name="Loose", from_mix=False)
    offset = verts.reshape(-1, 3) - center[0]
    xyz = center[0] + 1.15 * offset
    key.data.foreach_set("co", (xyz * 0.001).astype("f").ravel())
    tools.animate(key, "value", 1 - ease(times, 50.843, 50.862))
    # Small ratchet housing on the outside face, accessible from the rear.
    block = bmesh.new()
    bmesh.ops.create_cube(block, size=0.001)
    mesh = bpy.data.meshes.new("Cable tie lock")
    block.to_mesh(mesh)
    block.free()
    mesh.materials.append(mat)
    lock = tools.object_for(mesh.name, mesh)
    lock.location = 0.001 * (center[0] + [1.08, 0, 0])
    lock.scale = (2.75, 3.0, 3.35)
    bevel = lock.modifiers.new("Moulding", "BEVEL")
    bevel.width = 0.0001
    bevel.segments = 3
    tools.visibility(lock, times < TIE_START)


def _wrap(obj: Any, travel: Array, progress: Array, times: Array) -> None:
    """Transport the spiral ribbon along the same arch as the support."""
    # The spiral is stored in world coordinates, carriage end first.
    vertices = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", vertices.ravel())
    wrapped = bend_bundle(vertices * 1000) * 0.001
    obj.data.vertices.foreach_set("co", wrapped.astype("f").ravel())
    obj.data.update()
    if times[0] >= TIE_START and travel.any():
        obj.shape_key_add(name="Neutral")
        for k, (offset, weight) in enumerate(travel_samples(travel), 1):
            flex = bend_bundle(vertices * 1000, offset) * 0.001
            key = obj.shape_key_add(name=f"Travel {k:+d}", from_mix=False)
            key.data.foreach_set("co", flex.astype("f").ravel())
            tools.animate(key, "value", weight)
    _sweep(obj, progress)


def build(obj: Any, ident: int, states: Array, times: Array) -> None:
    """Both the wrap and the support follow the same carriage travel."""
    rows = states[:, ident]
    travel = states[:, SUPPORT, 8:10]
    if ident == SUPPORT:
        _tube(obj, travel, rows[:, 10])
        if times[-1] >= TIE_START:
            _tie(times)
    else:
        _wrap(obj, travel, rows[:, 5], times)
    locations = np.array(obj.location) + 0.001 * rows[:, 1:4]
    tools.animate(obj, "location", locations)
