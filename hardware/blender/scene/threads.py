"""Machine right-hand threads into the shared Blender meshes, in local metres."""

import math
from typing import Any, NamedTuple

from hardware.blender.parts import CAD_CHANNELS, FOOT_EXTENSION_MM
from hardware.blender.scene import gooseneck
from hardware.blender.scene.api import bmesh, bpy
from hardware.parts.standard import extrusion_spec

FOOT_SCREWS = tuple(
    i
    for i, (step, label) in enumerate(CAD_CHANNELS)
    if step == "frame_40_bumper_tnut" and label.startswith("Screw_")
)
EXTENSION = FOOT_EXTENSION_MM * 0.001
_LEAD_IN = 0.48  # Chamfer depth in pitches.
_DRILL_RADIUS = extrusion_spec.bore_diameter * 0.0005
_CELL = extrusion_spec.cell_offset * 0.001
# Hole centres in local metres. The motor connector offsets the origin by 2 mm.
_HOLES = {
    "Nema17Motor": [(x, y) for x in (-0.0155, 0.0155) for y in (-0.0135, 0.0175)],
    "Carriage": [(x, y) for x in (-0.008, 0.008) for y in (-0.0075, 0.0075)],
    "Extrusion2040_190mm": [(-_CELL, 0.0), (_CELL, 0.0)],
}


class _Thread(NamedTuple):
    axes: tuple[int, int, int]
    radius: float
    pitch: float
    phase: float
    inside: bool


def _thread(obj: Any, label: str) -> _Thread:
    """Express the same right-handed helix in each mating part's local frame."""
    diameter = obj["Thread diameter (mm)"]
    pitch = obj["Thread pitch (mm)"] * 0.001
    inside = not label.startswith(("Screw_", "Grub screw", "Solenoid body"))
    # T-nuts are bored along local Y. All other threads run along local Z.
    axes = (2, 0, 1) if label.startswith("TNut_") else (0, 1, 2)
    a, _, axis = axes
    m = obj.matrix_world
    world = max(range(3), key=lambda k: abs(m[k][axis]))
    u, v = (world + 1) % 3, (world + 2) % 3
    turn = math.atan2(m[v][a], m[u][a]) / math.tau
    # The bracket insert defines the datum at the root, half a turn from the crest.
    datum = 0.0
    if diameter == 6.35:
        datum = gooseneck.BRACKET_THREAD_Z * 0.001 + pitch / 2
    phase = m[world][axis] * (turn - (m[world][3] - datum) / pitch)
    phase = round(float(phase) % 1, 3) % 1
    return _Thread(axes, diameter * 0.0005, pitch, phase, inside)


def _profile(inside: bool) -> list[tuple[float, float]]:
    """Axial position and radial cut in pitches for a 60° thread."""
    # Flat crest, straight flanks and a small blend into the root. The bore
    # crest truncates at 5H/8, leaving clearance to the 17H/24 screw root.
    limit = 5 / 8 if inside else 17 / 24
    end = 1 / 16 + limit / 2
    h = math.sqrt(3) / 2
    flank = [
        (1 / 16, 0.0),
        (1 / 16 + 0.035, h * 0.07),
        (end - 0.025, h * (limit - 0.05)),
        (end, h * (limit - 0.012)),
        (end + 0.025, h * limit),
    ]
    return [(-x, y) for x, y in reversed(flank)] + flank


def _helix(
    mesh: Any,
    lower: list[Any],
    upper: list[Any],
    center: tuple[float, float],
    thread: _Thread,
    material: int,
) -> None:
    """Join two circular edge loops with a continuous, right-handed thread."""
    (a, b, axis), radius, pitch, phase, inside = thread
    cx, cy = center
    lo, hi = lower[0].co[axis], upper[0].co[axis]
    # Follow the flanks so each crest forms a continuous edge loop.
    profile = _profile(inside)
    start = math.floor(lo / pitch - phase) - 1
    end = math.ceil(hi / pitch - phase) + 2
    columns = []
    point = [0.0, 0.0, 0.0]
    for low, high in zip(lower, upper, strict=True):
        turn = math.atan2(low.co[b] - cy, low.co[a] - cx) / math.tau
        x, y = math.cos(math.tau * turn), math.sin(math.tau * turn)
        column = []
        for n in range(start, end):
            for offset, depth in profile:
                z = pitch * (n + phase + turn + offset)
                if z < lo + 1e-7:
                    column.append(low)
                elif z > hi - 1e-7:
                    column.append(high)
                else:
                    fade = min(1.0, (hi - z) / pitch, (z - lo) / pitch)
                    cut = pitch * depth * fade
                    if not inside:
                        cut = max(cut, _LEAD_IN * pitch - (z - lo))
                    r = radius - cut
                    point[a], point[b], point[axis] = cx + r * x, cy + r * y, z
                    column.append(mesh.verts.new(point))
        columns.append(column)

    # The last column meets the first one pitch farther along the axis.
    for j, right in enumerate(columns):
        left = columns[j - 1]
        if j == 0:
            right = right[len(profile) :]
        for k in range(1, len(right)):
            # A column clipped at a rim can repeat its endpoint.
            verts = [left[k - 1], right[k - 1]]
            if right[k] != right[k - 1]:
                verts.append(right[k])
            if left[k] != left[k - 1]:
                verts.append(left[k])
            if len(verts) < 3:
                continue
            if inside:
                verts.reverse()
            face = mesh.faces.new(verts)
            face.material_index = material
            face.smooth = True


def _cylinders(mesh: Any, label: str, thread: _Thread) -> list[set[Any]]:
    """Locate all shanks and bores before adding any thread faces."""
    if label == "Solenoid body":
        # Replace the CAD's annular grooves between the bevel and plain guide rod.
        bottom = min(v.co.z for v in mesh.verts)
        grooves = {
            f for f in mesh.faces if 0.00008 < f.calc_center_median().z - bottom < 0.004
        }
        return [grooves]

    # Filter on both span and diameter to preserve hex sockets and the
    # smooth Ø5 journal of an M4 shoulder screw.
    a, b, axis = thread.axes
    bore = _DRILL_RADIUS if label.startswith("Extrusion2040") else thread.radius
    sides = []
    for face in mesh.faces:
        heights = [v.co[axis] for v in face.verts]
        if max(heights) - min(heights) > thread.pitch:
            sides.append(face)
    return [
        {
            f
            for f in sides
            if all(
                abs(math.hypot(v.co[a] - x, v.co[b] - y) - bore) < 0.000005
                for v in f.verts
            )
        }
        for x, y in _HOLES.get(label, [(0.0, 0.0)])
    ]


def _frame_spans(
    mesh: Any,
    lower: list[Any],
    upper: list[Any],
    center: tuple[float, float],
    radius: float,
) -> list[tuple[list[Any], list[Any]]]:
    """Tap the two ends of the rail and keep the drilled centre smooth."""
    cx, cy = center
    lo, hi = lower[0].co.z, upper[0].co.z
    depth = extrusion_spec.end_tap_depth * 0.001
    start, end = [
        [mesh.verts.new((v.co.x, v.co.y, z)) for v in lower]
        for z in (lo + depth, hi - depth)
    ]
    for j in range(len(lower)):
        mesh.faces.new((start[j - 1], end[j - 1], end[j], start[j])).smooth = True
    # Widen the entrance bevels from the drill size to the major diameter.
    scale = radius / _DRILL_RADIUS
    for v in mesh.verts:
        if (
            abs(v.co.z) >= hi - 1e-7
            and math.hypot(v.co.x - cx, v.co.y - cy) < _DRILL_RADIUS + 0.0002
        ):
            v.co.x = cx + (v.co.x - cx) * scale
            v.co.y = cy + (v.co.y - cy) * scale
    return [(lower, start), (end, upper)]


def _cut(mesh: Any, label: str, sides: set[Any], thread: _Thread, foot: bool) -> None:
    """Replace only the shank or bore between the original CAD bevels."""
    a, b, axis = thread.axes
    if not sides:
        raise ValueError(f"{label}: no threadable shank or bore")
    material = next(iter(sides)).material_index
    rim = {
        v
        for f in sides
        for e in f.edges
        if any(other not in sides for other in e.link_faces)
        for v in e.verts
    }
    lo, hi = min(v.co[axis] for v in rim), max(v.co[axis] for v in rim)
    cx = sum(v.co[a] for v in rim) / len(rim)
    cy = sum(v.co[b] for v in rim) / len(rim)

    def angle(v: Any) -> float:
        return math.atan2(v.co[b] - cy, v.co[a] - cx)

    lower = sorted((v for v in rim if abs(v.co[axis] - lo) < 1e-6), key=angle)
    upper = sorted((v for v in rim if abs(v.co[axis] - hi) < 1e-6), key=angle)
    if len(lower) < 12 or len(lower) != len(upper) or len(rim) != 2 * len(lower):
        raise ValueError(f"{label}: mismatched thread rims")
    bmesh.ops.delete(mesh, geom=list(sides), context="FACES")

    if not thread.inside:
        # Lead-in chamfer at the entering end. The drive and underside
        # of the head retain the original CAD dimensions.
        scale = 1 - _LEAD_IN * thread.pitch / thread.radius
        for v in mesh.verts:
            if v.co[axis] <= lo + 1e-7:
                v.co[a] = cx + (v.co[a] - cx) * scale
                v.co[b] = cy + (v.co[b] - cy) * scale
                if foot:
                    v.co.z -= EXTENSION

    spans = [(lower, upper)]
    if label.startswith("Extrusion2040"):
        spans = _frame_spans(mesh, lower, upper, (cx, cy), thread.radius)
    for low, high in spans:
        _helix(mesh, low, high, (cx, cy), thread, material)


def _foot_keys(obj: Any) -> None:
    """Restore the full M5 × 16 when free, compressing only the buried tip."""
    start = min(v.co.z for v in obj.data.vertices) + EXTENSION + 0.001
    seated = obj.shape_key_add(name="Seated")
    obj.shape_key_add(name="Free tip").value = 0
    for point, vertex in zip(seated.data, obj.data.vertices, strict=True):
        if point.co.z < start:
            point.co.z += EXTENSION * (start - point.co.z) / (EXTENSION + 0.001)
            vertex.co.z = point.co.z


def _threaded_mesh(
    obj: Any, graph: Any, label: str, thread: _Thread, foot: bool
) -> Any:
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    mesh = bmesh.new()
    try:
        mesh.from_mesh(data)
        if label.startswith("Screw_BHCS"):
            # Bevels can collapse to a zero-width ring at the socket.
            bmesh.ops.remove_doubles(mesh, verts=mesh.verts[:], dist=1e-8)
        for sides in _cylinders(mesh, label, thread):
            _cut(mesh, label, sides, thread, foot)
        mesh.normal_update()
        mesh.to_mesh(data)
        data.update()
    finally:
        mesh.free()
    return data


def build(names: tuple[str, ...], graph: Any) -> None:
    """Keep shared fasteners instanced when size, fit and clocking agree."""
    library = {}
    for i, (_, label) in enumerate(CAD_CHANNELS):
        obj = bpy.data.objects[names[i]]
        if "Thread pitch (mm)" not in obj:
            continue
        thread = _thread(obj, label)
        key = (obj.data, thread)
        foot = i in FOOT_SCREWS
        if key not in library:
            library[key] = _threaded_mesh(obj, graph, label, thread, foot)
        obj.modifiers.clear()
        obj.data = library[key].copy() if foot else library[key]
        if foot:
            _foot_keys(obj)
