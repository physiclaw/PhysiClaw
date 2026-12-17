"""Cut visual threads into evaluated Blender parts before animation."""

import math
from importlib import import_module
from typing import Any

SLIDE_NUTS = (1, 2, 4, 5, 7, 8, 9, 10)
CAP_SCREWS = tuple(range(12, 20))
RAIL_CLOSEUP_SCREWS = (73, 140)
CAMERA_SCREWS = (273, 275)
FRAME_HARDWARE = SLIDE_NUTS + CAP_SCREWS + RAIL_CLOSEUP_SCREWS + CAMERA_SCREWS
BRACKET_SCREWS = (23, 24, 28, 29, 33, 34, 38, 39)
FOOT_SCREWS = (42, 45, 48, 51)
PITCH = 0.0008
TIP_START = 0.027
TIP_END = 0.027975
EXTENSION = 0.004


def extended_z(z: float) -> float:
    """Target Z in metres for the fully extended M5 × 16 tip shape key."""
    return z + EXTENSION * min(1.0, max(0.0, (z - TIP_START) / (TIP_END - TIP_START)))


def build(names: tuple[str, ...], graph: Any) -> None:
    """Bake the threaded fasteners once in the shared part library."""
    bpy = import_module("bpy")
    Matrix = import_module("mathutils").Matrix
    for i in (*FRAME_HARDWARE, *BRACKET_SCREWS, *FOOT_SCREWS):
        obj = bpy.data.objects[names[i]]
        mesh = bpy.data.meshes.new_from_object(
            obj.evaluated_get(graph), depsgraph=graph
        )
        mesh.transform(obj.matrix_world)
        obj.modifiers.clear()
        obj.data = mesh
        obj.matrix_world = Matrix.Identity(4)
        apply_threads(obj, i)
        if i in FOOT_SCREWS:
            obj.shape_key_add(name="Seated")
            key = obj.shape_key_add(name="Free tip")
            for point in key.data:
                point.co.z = extended_z(point.co.z)


def apply_threads(obj: Any, part_id: int) -> None:
    """Replace just the long cylinder between the original two bevel rings."""
    foot = part_id in FOOT_SCREWS
    inside = part_id in SLIDE_NUTS
    cap = part_id in CAP_SCREWS
    rail = part_id in RAIL_CLOSEUP_SCREWS
    tripod = part_id == 275
    # Use the right-handed YZX basis for fasteners running along X.
    horizontal = cap or part_id == 273
    a, b, axis = (1, 2, 0) if horizontal else (0, 1, 2)
    pitch = 0.001 if cap else PITCH
    major_radius = 0.003 if cap else 0.0025
    min_span = 0.004 if inside else 0.008
    if rail:
        # The M3 × 8 shank is slightly shorter than 8 mm between bevels.
        pitch, major_radius, min_span = 0.0005, 0.0015, 0.007
    if tripod:
        pitch, major_radius = 0.0254 / 20, 0.0254 / 8
    bmesh = import_module("bmesh")
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        cx = cy = 0.0
        if inside:
            # The nut's plain bore occupies its entire 5 mm major diameter.
            # Leave the surrounding shoulder and both entrance bevels intact.
            cx, cy = [
                (min(v.co[k] for v in mesh.verts) + max(v.co[k] for v in mesh.verts))
                / 2
                for k in (a, b)
            ]
        sides = []
        for face in mesh.faces:
            heights = [v.co[axis] for v in face.verts]
            if max(heights) - min(heights) < min_span:
                continue
            if inside and any(
                abs(math.hypot(v.co[a] - cx, v.co[b] - cy) - 0.0025) > 0.00001
                for v in face.verts
            ):
                continue
            sides.append(face)
        if not sides:
            raise ValueError(f"{obj.name} has no straight shank or bore")
        material = sides[0].material_index
        rim = {v for f in sides for v in f.verts}
        lo, hi = min(v.co[axis] for v in rim), max(v.co[axis] for v in rim)
        cx = sum(v.co[a] for v in rim) / len(rim)
        cy = sum(v.co[b] for v in rim) / len(rim)

        def angle(v: Any) -> float:
            return math.atan2(v.co[b] - cy, v.co[a] - cx)

        lower = sorted((v for v in rim if v.co[axis] < (lo + hi) / 2), key=angle)
        upper = sorted(rim.difference(lower), key=angle)
        if len(lower) != len(upper):
            raise ValueError(f"{obj.name} has mismatched shank rings")
        bmesh.ops.delete(mesh, geom=sides, context="FACES")

        # Build the helix at full pitch. Store its last five turns inside the
        # buried tip so the moving shape key only affects the hidden end.
        top = extended_z(hi) if foot else hi
        count = math.ceil((top - lo) * 16 / pitch)
        rays = [(angle(v) / math.tau, v.co[a] - cx, v.co[b] - cy) for v in lower]
        prev = lower
        for i in range(1, count + 1):
            row = upper
            if i < count:
                z = lo + (top - lo) * i / count
                stored = z
                if foot and z > TIP_START:
                    stored -= (
                        EXTENSION * (z - TIP_START) / (TIP_END + EXTENSION - TIP_START)
                    )
                fade = min(1.0, (z - lo) / pitch, (top - z) / pitch)
                row = []
                for phase, x, y in rays:
                    u = abs(((z - lo) / pitch - phase) % 1.0 - 0.5)
                    if inside or cap or rail or tripod:
                        # 60° thread profile, with the internal crest truncated
                        # at 5H/8 and the external root at 17H/24.
                        h = math.sqrt(3) * pitch / 2
                        limit = 5 / 8 if inside else 17 / 24
                        depth = h * min(limit, max(0.0, 2 * u - 1 / 8))
                        relief = depth / major_radius
                    else:
                        # Preserve the slightly shallower button head detail.
                        relief = min(1.0, max(0.0, (u - 0.065) / 0.34)) * (
                            0.00032 / 0.0025
                        )
                    radius = 1.0 - fade * relief
                    px, py = cx + x * radius, cy + y * radius
                    point = (stored, px, py) if horizontal else (px, py, stored)
                    row.append(mesh.verts.new(point))
            for j in range(len(row)):
                quad = (prev[j - 1], prev[j], row[j], row[j - 1])
                face = mesh.faces.new(quad[::-1] if inside else quad)
                face.material_index = material
                face.smooth = True
            prev = row
        mesh.normal_update()
        mesh.to_mesh(obj.data)
        obj.data.update()
    finally:
        mesh.free()
