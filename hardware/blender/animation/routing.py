"""Native animation for the two GT2 paths, cable looms and PTFE support.

All dimensions and animation inputs are in mm. Modifier, curve and shape
keys live in the saved Blender file and need no scripts during playback.
"""

from collections.abc import Iterable, Sequence
from importlib import import_module
from math import pi
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

bpy = import_module("bpy")
tools = import_module("scene_tools")
_smooth = import_module("middle").ease
Vector = import_module("mathutils").Vector


class Splice(NamedTuple):
    length: float  # Stock lead to the middle of the joint, in mm.
    trim: float
    sleeve: float
    contact: float
    cover: float
    sealed: float


BELTS = (334, 335)
COIL = {
    426: Splice(35, 37.012, 37.244, 37.452, 37.562, 37.665),
    427: Splice(45, 37.062, 37.315, 37.735, 37.798, 37.866),
}
BENCH_LENGTH = 67
STRIP = 1.4
# Put the ground halfway between the mounting screws, clear of the holes.
GROUND_DROP = 2.7
# From the tie exit, the loose lead clears the harness and hangs down.
GROUND_TAIL = np.array(
    [
        [-63.75, 186.65, 68],
        [-65, 195, 68],
        [-70, 201, 67.5],
        [-77, 205, 66],
        [-85, 208, 63.5],
        [-92, 210, 59],
        [-98, 211, 53],
    ]
)
GROUND_STRIP = 4.0
SPINDLE_STRIP = 3.0
TIE_START = 50.801
MOTORS = (*range(436, 440), *range(444, 448))
DYNAMIC = frozenset((323, *BELTS, 376, 425, *COIL, 428, 429, 430, *MOTORS))


def _animate(data: Any, channel: str, values: Array) -> None:
    values = np.asarray(values)
    if np.all(values == values[0]):
        setattr(data, channel, values[0].tolist())
        return
    for i in tools.keyframes(values):
        setattr(data, channel, values[i].tolist())
        data.keyframe_insert(channel, frame=int(i) + 1)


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


TAIL = _fold()
TAIL_LENGTH = np.linalg.norm(np.diff(TAIL, axis=0), axis=1).sum()
# Fixed counts per wrap let the path change shape without changing topology.
WRAPS = (31, 61, 31, 62, 61, 30, 31)


def _route(upper: bool, x: float, y: float, motor: float) -> Array:
    """Keep the toothed face on the motor and the back on smooth idlers."""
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
    for i, count in enumerate(WRAPS, 1):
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
    path = np.empty((2 * len(TAIL) + 2 + sum(WRAPS), 3))
    path[:, 2] = z
    n = len(TAIL)
    path[:n, :2] = TAIL + (x, y)
    path[-n:, :2] = TAIL[::-1] * (-1, 1) + (x, y)
    path[:n, 2] = path[-n:, 2] = fold_z
    path[n + 1 : -n - 1, :2] = np.concatenate(samples)
    path[n, :2] = path[[n - 1, n + 1], :2].mean(axis=0)
    path[-n - 1, :2] = path[[-n - 2, -n], :2].mean(axis=0)
    path[:, 0] *= mirror
    return path


def _guide(upper: bool, rows: Array) -> Any:
    """Propagate carriage travel from the short polyline to the 31k mesh vertices."""
    name = "GT2 path " + ("B" if upper else "A")
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.use_path = False
    path = tools.object_for(name, data)
    path.hide_render = True
    path.hide_set(True)
    spline = data.splines.new("POLY")
    spline.points.add(2 * len(TAIL) + 1 + sum(WRAPS))
    values = rows[:, 8:11]
    indices = tools.keyframes(values)
    last = None
    for index in indices:
        sample = tuple(float(x) for x in values[index])
        if sample != last:
            xyz = _route(upper, *sample) * 0.001
            if last is None:
                co = np.column_stack((xyz, np.ones(len(xyz)))).astype("f")
                spline.points.foreach_set("co", co.ravel())
                path.shape_key_add(name="Basis")
                data.shape_keys.use_relative = False
                key = data.shape_keys.key_blocks[0]
            else:
                key = path.shape_key_add(name=f"Route {index + 1}", from_mix=False)
                key.data.foreach_set("co", xyz.astype("f").ravel())
            key.interpolation = "KEY_LINEAR"
            last = sample
        data.shape_keys.eval_time = data.shape_keys.key_blocks[-1].frame
        data.shape_keys.keyframe_insert("eval_time", frame=int(index) + 1)
    return path


def _belt(obj: Any, upper: bool, rows: Array) -> None:
    # The stock meshes contain 13 sections per 2 mm tooth. Keep the CAD
    # profile, smooth normals, winding, pitch and material of every section.
    if (
        np.all(rows[:, 5] == 1)
        and np.all(rows[:, 6] == 1)
        and not rows[:, 8:].any()
        and not rows[:, 0].any()
    ):
        return
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.matrix_world.identity()
    n = len(mesh.vertices) // 4
    xyz = np.empty((n, 4, 3), "f")
    mesh.vertices.foreach_get("co", xyz.ravel())
    period = np.abs(xyz[:13, 0, 0] - xyz[0, 0, 0])
    length = np.linalg.norm(np.diff(_route(upper, 0, 0, 0), axis=0), axis=1).sum()
    distance = (np.arange(n) // 13) * 2 + np.resize(period, n) * 1000
    distance[-1] = length
    attr = mesh.attributes.new("GT2 section", "FLOAT_VECTOR", "POINT")
    profile = np.empty_like(xyz)
    profile[:, :, 0] = distance[:, None] / length
    profile[:, :, 1] = -0.00069
    profile[:, 1:3, 1] += np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=1)[:, None]
    if upper:
        profile[:, :, 1] *= -1
    profile[:, :, 2] = (-0.003, -0.003, 0.003, 0.003)
    attr.data.foreach_set("vector", profile.ravel())

    curve = _guide(upper, rows)
    group = bpy.data.node_groups.new(curve.name + " • 2 mm pitch", "GeometryNodeTree")
    for socket in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            name="Belt", in_out=socket, socket_type="NodeSocketGeometry"
        )
    obj.modifiers.new("Carriage travel", "NODES").node_group = group

    def node(
        kind: str,
        x: int,
        y: int,
        inputs: Iterable[tuple[int | str, Any]] = (),
        **props: Any,
    ) -> Any:
        n = group.nodes.new(kind)
        n.location = (x * 210, y * 210)
        for prop, value in props.items():
            setattr(n, prop, value)
        for port, value in inputs:
            if isinstance(value, bpy.types.NodeSocket):
                group.links.new(value, n.inputs[port])
            else:
                n.inputs[port].default_value = value
        return n.outputs

    def value(label: str, x: int, y: int, series: Array) -> Any:
        out = node("ShaderNodeValue", x, y, label=label)[0]
        _animate(out, "default_value", series)
        return out

    def vec(op: str, x: int, y: int, a: Any, b: Any) -> Any:
        k = "Scale" if op == "SCALE" else 1
        return node("ShaderNodeVectorMath", x, y, [(0, a), (k, b)], operation=op)[0]

    def math(op: str, x: int, y: int, a: Any, b: Any) -> Any:
        return node("ShaderNodeMath", x, y, [(0, a), (1, b)], operation=op)[0]

    source = node("NodeGroupInput", 1, 2)[0]
    guide = node("GeometryNodeObjectInfo", 2, 1, [(0, curve)])["Geometry"]
    section = node(
        "GeometryNodeInputNamedAttribute",
        0,
        0,
        [(0, attr.name)],
        data_type="FLOAT_VECTOR",
    )[0]
    s, w, h = node("ShaderNodeSeparateXYZ", 1, 0, [(0, section)])
    # As each tail folds, the clamp gains the length around that post.
    # Collapse unthreaded sections onto a single end ring to retain caps.
    if not np.all(rows[:, 5:7] == 1):
        # Thread both belts left to right. B's mirrored path ends on the left.
        left = np.minimum(2 * rows[:, 6], 1)
        right = np.maximum(2 * rows[:, 6] - 1, 0)
        first, last = (right, left) if upper else (left, right)
        start = (1 - first) * (TAIL_LENGTH / length)
        stop = 1 - (1 - last) * (TAIL_LENGTH / length)
        end = start + (stop - start) * rows[:, 5]
        cut = node(
            "ShaderNodeClamp",
            2,
            -1,
            [(0, s), (1, value("Start", 1, -1, start)), (2, value("End", 1, -2, end))],
        )[0]
        moving = math("COMPARE", 3, -2, cut, s)
        moving.node.inputs[2].default_value = 0.0000001
        root = (
            math("MINIMUM", 4, -2, w, -0.000045)
            if not upper
            else math("MAXIMUM", 4, -2, w, 0.000045)
        )
        w = node(
            "GeometryNodeSwitch",
            5,
            -2,
            [(0, moving), (1, root), (2, w)],
            input_type="FLOAT",
        )[0]
        s = cut
    sample = node("GeometryNodeSampleCurve", 3, 1, [(0, guide), ("Factor", s)])
    right = vec("CROSS_PRODUCT", 4, 0, (0, 0, 1), sample["Tangent"])
    width = vec("SCALE", 6, 0, right, w)
    up = node("ShaderNodeCombineXYZ", 6, -1, [(2, h)])[0]
    center = vec("ADD", 7, 1, sample["Position"], width)
    pos = vec("ADD", 8, 1, center, up)
    if rows[:, 0].any():
        # Spread the lift along each straight run but confine the half
        # twist to the last 32 mm next to each slot. The folds turn rigidly
        # with the clamp about the common axis through the slot mouths.
        near = math("MINIMUM", 7, -1, s, math("SUBTRACT", 6, -2, 1, s))

        def falloff(span: float, y: int) -> Any:
            return node(
                "ShaderNodeMapRange",
                8,
                y,
                [
                    (0, near),
                    (1, (TAIL_LENGTH + span) / length),
                    (2, TAIL_LENGTH / length),
                ],
                interpolation_type="SMOOTHERSTEP",
            )[0]

        angle = math(
            "MULTIPLY", 9, -1, falloff(32, -1), value("Clamp roll", 8, -3, rows[:, 7])
        )
        lift = math(
            "MULTIPLY",
            9,
            -3,
            falloff(65, -4),
            value("Clamp lift", 8, -6, rows[:, 0] * 0.001),
        )
        pos = node(
            "ShaderNodeVectorRotate",
            10,
            1,
            [(0, pos), (1, (0, 0.016245, 0.0851)), ("Angle", angle)],
            rotation_type="X_AXIS",
        )[0]
        pos = vec(
            "ADD", 11, 1, pos, node("ShaderNodeCombineXYZ", 10, -1, [(2, lift)])[0]
        )
    geom = node("GeometryNodeSetPosition", 12, 2, [(0, source), ("Position", pos)])[0]
    node("NodeGroupOutput", 13, 2, [(0, geom)])


def _visibility(obj: Any, hidden: Array) -> None:
    _animate(obj, "hide_render", hidden)
    _animate(obj, "hide_viewport", hidden)


# The CAD path is two cubics in the vertical plane through both sockets.
# Recover the station and cross-section offsets of the wires and the wrap
# on that path, then carry them onto the same rounded bend as the tube.
TUBE_LENGTH = 253.47329
CARRIAGE = np.array([0.0, 10.5])
HOLDER = np.array([-65.0, 177.0])


def _arch(station: Array, offset: Array, lift: float = 0) -> tuple[Array, Array, Array]:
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
        if _lengths(path)[-1] < TUBE_LENGTH:
            lo = rise
        else:
            hi = rise
    point, tangent = _sections(path, station)
    xy = CARRIAGE + offset + point[:, :1] * direction
    center = np.column_stack((xy, point[:, 1]))
    normal = np.column_stack((-tangent[:, 1:] * direction, tangent[:, 0]))
    across = np.array([-direction[1], direction[0], 0.0])
    return center, normal, across


def _sections(spine: Array, s: Array) -> tuple[Array, Array]:
    """Return centre and forward tangent for each station along the tube."""
    along = _lengths(spine)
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


def _bend_bundle(points: Array, offset: Array | None = None) -> Array:
    """Transport a CAD ribbon or Bézier controls without twisting the bundle."""
    v = points.reshape(-1, 3)
    chord = HOLDER - CARRIAGE
    width = np.linalg.norm(chord)
    direction = chord / width
    along = (v[:, :2] - CARRIAGE) @ direction
    across = (v[:, :2] - CARRIAGE) @ np.array([-direction[1], direction[0]])

    spine = stock_path()
    # Start with polar angle, then project along the nearest path tangent.
    h = v[:, 2] - 98 + 11.5 * _smooth(along / width, 0, 1)
    s = np.arctan2(np.maximum(h, 0), width * 0.5 - along) * TUBE_LENGTH / pi
    planar = np.column_stack((along, v[:, 2]))
    for _ in range(4):
        center, tangent = _sections(spine, s)
        s += ((planar - center) * tangent).sum(axis=1)
        np.clip(s, 0, TUBE_LENGTH, out=s)
    center, tangent = _sections(spine, s)
    radial = ((planar - center) * tangent[:, ::-1] * [-1, 1]).sum(axis=1)
    curve, normal, side = _arch(s, np.zeros(2) if offset is None else offset)
    bent: Array = curve + radial[:, None] * normal + across[:, None] * side
    return bent.reshape(points.shape)


def _travel(travel: Array) -> Iterable[tuple[Array, Array]]:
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
    station = np.linspace(0, TUBE_LENGTH, rings)
    angle = np.arange(sides) * (2 * pi / sides)
    m = np.asarray(obj.matrix_world)

    def tube_mesh(offset: Array, raise_end: float = 0) -> Array:
        center, normal, side = _arch(station, offset, raise_end)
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
        _animate(key, "value", weight)

    if lift.any():
        pose("Free end", tube_mesh(np.zeros(2), 26), lift)
    for k, (offset, weight) in enumerate(_travel(travel), 1):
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
    _animate(mod, "threshold", 1 - progress)


def _controls(obj: Any) -> Array:
    return (
        np.array(
            [
                (p.co, p.handle_left, p.handle_right)
                for p in obj.data.splines[0].bezier_points
            ]
        )
        * 1000
    )


def _samples(ctrl: Array, resolution: int) -> Array:
    t = np.arange(resolution) / resolution
    u = 1 - t
    basis = np.column_stack((u**3, 3 * u**2 * t, 3 * t**2 * u, t**3))
    spans = np.stack((ctrl[:-1, 0], ctrl[:-1, 2], ctrl[1:, 1], ctrl[1:, 0]), axis=1)
    points = (basis @ spans).reshape(-1, 3)
    return np.vstack((points, ctrl[-1, 0]))


def _lengths(points: Array) -> Array:
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate((np.zeros(1), np.cumsum(steps)))


def _shape(obj: Any, label: str, ctrl: Array, weight: Array) -> None:
    if not weight.any():
        return
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name=label, from_mix=False)
    for p, (co, left, right) in zip(key.data, ctrl * 0.001, strict=True):
        p.co, p.handle_left, p.handle_right = co, left, right
    _animate(key, "value", weight)


def _bench(ctrl: Array, distance: Array) -> Array:
    """Bend stock leads up on the bench so both joints are in plain sight."""
    turn = np.minimum(distance / 12, pi / 2)
    line: Array = np.zeros_like(ctrl)
    line[:, :, 0] = -12 * np.sin(turn)
    line[:, :, 2] = 12 * (1 - np.cos(turn)) + np.maximum(0, distance - 6 * pi)
    line += _smooth(distance, 100, 155)[:, :, None] * (ctrl - line)
    return line


def _sleeve(name: str, material: str, outer: float, inner: float, length: float) -> Any:
    """A small annular sleeve with a rolled lip. Local Z follows the wire."""
    mesh = bpy.data.meshes.new(name)
    obj = tools.object_for(name, mesh)
    mesh.materials.append(bpy.data.materials[material])
    z = length / 2
    profile = [
        (inner, -z),
        (outer - 0.055, -z),
        (outer, -z + 0.055),
        (outer, z - 0.055),
        (outer - 0.055, z),
        (inner, z),
    ]
    n = 24
    points = [
        (0.001 * r * np.cos(a), 0.001 * r * np.sin(a), 0.001 * h)
        for r, h in profile
        for a in np.arange(n) * 2 * pi / n
    ]
    faces = []
    for row in range(len(profile)):
        here = n * row
        nxt = n * ((row + 1) % len(profile))
        for i in range(n):
            j = (i + 1) % n
            faces.append((here + i, here + j, nxt + j, nxt + i))
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj.rotation_mode = "QUATERNION"
    return obj


def _joint(
    ident: int, times: Array, locations: Array, joints: Array, opacity: Array
) -> None:
    """Slide tubing on before the extension, then center it over the solder."""
    splice = COIL[ident]
    label = "Coil " + ("B" if ident == 427 else "A")
    xyz = locations + 0.001 * joints.mean(axis=1)
    tangents = joints[:, 1] - joints[:, 0]
    rotation = np.array(
        [Vector((0, 0, 1)).rotation_difference(Vector(v)) for v in tangents]
    )
    up = np.array([0, 0, 0.001])
    if times[0] < splice.sealed and times[-1] >= splice.trim:
        # Drop the stripped extension onto the bare end. Once the tubing
        # covers the joint, the continuous CAD lead takes over for routing.
        def piece(
            name: str,
            material: str,
            radius: float,
            length: float,
            offset: Array | float,
            start: float,
        ) -> Any:
            obj = _sleeve(label + " • " + name, material, radius, 0.035, length)
            _visibility(obj, (times < start) | (times >= splice.sealed))
            _animate(obj, "location", xyz + np.asarray(offset)[..., None] * up)
            return obj

        copper = "Harness • Stranded bare copper"
        piece("Stripped end", copper, 0.32, STRIP, -STRIP / 2, splice.trim + 0.039)
        start = splice.contact - 0.052
        gap = 32 * (1 - _smooth(times, start, splice.contact))
        piece("Extension end", copper, 0.32, STRIP, gap + STRIP / 2, start)
        length = BENCH_LENGTH - splice.length - STRIP
        piece(
            "Extension",
            "Harness • Vermilion PVC",
            0.55,
            length,
            gap + STRIP + length / 2,
            start,
        )
        solder = piece(
            "Solder", "Steel  |  Hardened nickel", 0.625, 2 * STRIP, 0, splice.contact
        )
        flow = _smooth(times, splice.contact, splice.contact + 0.047)
        _animate(
            solder,
            "scale",
            np.column_stack((np.ones((len(times), 2)), flow)),
        )
    if times[-1] < splice.sleeve:
        return
    tube = _sleeve(label + " • Insulation", "Harness • Heat shrink", 0.89, 0.68, 5.2)
    _visibility(tube, (times < splice.sleeve) | (opacity <= 0))
    _animate(tube, "color", np.column_stack((np.ones_like(locations), opacity)))
    slide = 10 - 18 * _smooth(times, splice.sleeve + 0.017, splice.sleeve + 0.067)
    slide += 8 * _smooth(times, splice.cover, splice.sealed - 0.026)
    radius = 1 - 0.21 * _smooth(times, splice.sealed - 0.026, splice.sealed)
    _animate(tube, "location", xyz + slide[:, None] * up)
    _animate(tube, "rotation_quaternion", rotation)
    _animate(tube, "scale", np.column_stack((radius, radius, np.ones_like(times))))


def _ground_tip(obj: Any, progress: Array) -> Array:
    """Align the first few mm of the original stranded copper with the insulation."""
    strand = _samples(_controls(obj), obj.data.resolution_u)
    lengths = _lengths(strand)
    direction = Vector(strand[lengths.searchsorted(GROUND_STRIP)] - strand[0])
    tangent = Vector(GROUND_TAIL[-1] - GROUND_TAIL[-2])
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.rotation_difference(tangent)
    return progress * (GROUND_STRIP / float(lengths[-1]))


def _spindle_tip(obj: Any, end: Array, lift: Array, length: Array) -> None:
    """Finish the downward run with copper that follows the red insulation."""
    if not length.any():
        return
    tip = _sleeve(
        obj.name + " • Spindle end",
        "Harness • Stranded bare copper",
        0.32,
        0.035,
        SPINDLE_STRIP,
    )
    _visibility(tip, length <= 0)
    xyz = end.copy()
    xyz[:, 2] += 0.001 * (lift - length / 2)
    _animate(tip, "location", xyz)
    scale = np.ones_like(xyz)
    scale[:, 2] = length / SPINDLE_STRIP
    _animate(tip, "scale", scale)


def _lead(
    obj: Any, ident: int, states: Array, times: Array, locations: Array, progress: Array
) -> Array:
    """Native Bézier leads. Leave the wire straight where a plug grips it."""
    rows = states[:, ident]
    coil = ident in COIL
    ctrl = _controls(obj)
    res = obj.data.resolution_u
    points = _samples(ctrl, res)
    arc = _lengths(points)
    total = arc[-1]
    # Measure both the knots and handles, so offsets blend smoothly.
    distance = arc[::res, None] + np.linalg.norm(ctrl - ctrl[:, :1], axis=2) * [
        0,
        -1,
        1,
    ]
    if coil or ident in MOTORS:
        axis, throw, lock, reach = (2, 7, 6, 26) if coil else (1, 20, 10, 62)
        weight = rows[:, 8 + axis] / throw * _smooth(progress, 0.81, 0.985)
        seated = ctrl.copy()
        seated[:, :, axis] += throw * _smooth(distance, total - reach, total - lock)
        if coil:
            # Space the raised bends apart without shifting the two vertical
            # tips. The longer lead runs above the shorter one.
            seated[-3, :, 2] += 0.8 if ident == 426 else -0.8
        _shape(obj, "Mate terminal", seated, weight)
    if ident in MOTORS:
        return progress

    # Switch from the straight bench leads to the installed path while
    # hidden. The rear bends keep the screw paths clear from the outset.
    start, center, stop = {426: (22, 48, 65), 427: (29, 55, 72), 428: (31, 57, 73)}[
        ident
    ]
    bend = _smooth(distance, start, center) - _smooth(distance, center, stop)
    routed = ctrl.copy()
    routed[:, :, 0] += (-4.7 if coil else 2.8) * bend
    if not coil:
        # Start the insulation 1 mm along the copper bend from the seam.
        # Blend back into the stock bend before the lower inlet.
        sleeve_offset = np.array([-1.08, 1.65, 1.39 - GROUND_DROP])
        routed += (1 - _smooth(distance, 0, 17))[:, :, None] * sleeve_offset
    installed = times >= 38.25
    _shape(obj, "Clear mounting screws", routed, installed.astype(float))
    # Blender trims by the length of the deformed spline. Match stations
    # on the original curve so the tips stop just outside the openings.
    active = _samples(routed, res)
    deformed = _lengths(active)
    result: Array = np.interp(progress * total, arc, deformed) / deformed[-1]
    if times[-1] >= 50.166:
        # Sweep the free leads around the tube in the same cross section as
        # the spiral. Keep the bench work and the later connector ends intact.
        origin = np.array(obj.location) * 1000
        tied = routed.copy()
        tied[14:105] = _bend_bundle(routed[14:105] + origin) - origin
        # Gather the leads side by side down the boss and round them out
        # below the band. Knot 107 starts the run towards the controller.
        x = {426: -65, 427: -66.25, 428: -63.75}[ident]
        tied[105] = (
            np.array([x, 181.65, 81]) - origin + [[0, 0, 0], [0, 0, 10.7], [0, 0, -6]]
        )
        tied[106] = (
            np.array([x, 186.65, 68]) - origin + [[0, 0, 0], [0, -5, 0], [0, 5, 0]]
        )
        if coil:
            # Ease the pair back up towards the terminals from below the tie.
            offset = ident - 426
            tied[107, 0] = [-59 - offset, 190 + 1.6 * offset, 77]
            tied[107, 0] -= origin
            tangent = np.array([2.5, 0.2, 4.6])
            tied[107, 1] = tied[107, 0] - tangent
            tied[107, 2] = tied[107, 0] + tangent
            # End the insulation 0.3 mm inside the spindle block. Keep the
            # final span vertical as each stripped end enters its bore.
            tied[-1, :, 2] += 1.05
            tied[-2, 1:, :2] = tied[-2, 0, :2]
        else:
            # Leave the incoming bend intact at the tie and ease away from it.
            tied[106, 2] = tied[106, 0] + [0, 3, 0]
            handles = np.gradient(GROUND_TAIL, axis=0)[1:] / 3
            tied[107:, 0] = GROUND_TAIL[1:] - origin
            tied[107:, 1] = tied[107:, 0] - handles
            tied[107:, 2] = tied[107:, 0] + handles
        fit = _smooth(times, 50.166, 50.225)
        _shape(obj, "Follow PTFE support", ctrl + tied - routed, fit)
        # Once tied, the short leads follow the carriage, the arc follows
        # the tube and the controller ends stay seated in the terminals.
        if times[0] >= TIE_START:
            travel_xy = states[:, 323, 8:10]
            for k, (shift, weight) in enumerate(_travel(travel_xy), 1):
                flex = ctrl.copy()
                flex[:14, :, :2] += shift
                flex[14:105] += (
                    _bend_bundle(routed[14:105] + origin, shift) - origin - tied[14:105]
                )
                _shape(obj, f"Travel {k:+d}", flex, weight)
        # Fan the tips out above the opening until the camera settles.
        clear = fit - _smooth(times, 50.5, 50.52)
        if clear.any():
            tip = distance[13:24] - distance[13, 0]
            lean = (tied[13, 0, 0] + origin[0]) * 0.055
            loose = tied[13, 0] + tip[:, :, None] * [lean, -0.13, 0.98]
            free = ctrl.copy()
            free[13:24] += (loose - tied[13:24]) * (1 - _smooth(tip, 18, 26))[
                :, :, None
            ]
            _shape(obj, "Clear socket", free, clear)
        lengths = _lengths(_samples(tied, res))
        # Traverse the lengthened exit bend at the same speed as the arch.
        # Map the loose tail as one span so its speed follows the new curve.
        end = np.arange(106 * res, len(arc)) if coil else [106 * res, len(arc) - 1]
        stations = np.r_[0 : 14 * res + 1, end]
        travel = progress * total
        if coil:
            # Include the copper in the same continuous reveal as the lead.
            travel += SPINDLE_STRIP * _smooth(progress, 0.9, 1)
            _spindle_tip(
                obj,
                locations + 0.001 * tied[-1, 0],
                rows[:, 10],
                np.clip(travel - total, 0, SPINDLE_STRIP),
            )
        trim = np.interp(travel, arc[stations], lengths[stations]) / lengths[-1]
        result += fit * (trim - result)
    if coil:
        bench = _bench(ctrl, distance)
        _shape(obj, "Prepare on bench", bench, (~installed).astype(float))
        straight = _samples(bench, res)
        straight_arc = _lengths(straight)
        splice = COIL[ident]
        at = splice.length
        stock = 58 - (58 - at + STRIP) * _smooth(
            times, splice.trim, splice.trim + 0.039
        )
        stock = np.where(times < splice.sealed, stock, BENCH_LENGTH)
        result[~installed] = (
            np.interp(stock[~installed], arc, straight_arc) / straight_arc[-1]
        )

        def joint_ends(path: Array, lengths: Array) -> Array:
            pos = np.interp(at, arc, lengths)
            return np.array(
                [np.interp([pos - 2, pos + 2], lengths, x) for x in path.T]
            ).T

        joints = np.where(
            installed[:, None, None],
            joint_ends(active, deformed),
            joint_ends(straight, straight_arc),
        )
        if times[0] >= TIE_START:
            joints[:, :, :2] += states[:, 323, None, 8:10]
        alpha = rows[:, 4]
        _animate(obj, "color", np.column_stack((np.ones_like(locations), alpha)))
        # The heat shrink travels with the prepared lead, then reappears
        # only after the wire reaches the splice on the rear of the holder.
        sleeve = np.where(installed, _smooth(progress * total, at + 2.6, at + 6), alpha)
        _joint(ident, times, locations, joints, sleeve)
    return result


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
    progress = _smooth(times, TIE_START, 50.843)
    _sweep(tie, progress)
    _visibility(tie, progress <= 0)
    # Cinch the loop about the buckle after the tip returns to it.
    tie.shape_key_add(name="Snug")
    key = tie.shape_key_add(name="Loose", from_mix=False)
    offset = verts.reshape(-1, 3) - center[0]
    xyz = center[0] + 1.15 * offset
    key.data.foreach_set("co", (xyz * 0.001).astype("f").ravel())
    _animate(key, "value", 1 - _smooth(times, 50.843, 50.862))
    # Small ratchet housing on the outside face, accessible from the rear.
    bm = import_module("bmesh")
    block = bm.new()
    bm.ops.create_cube(block, size=0.001)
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
    _visibility(lock, times < TIE_START)


def build(objects: Sequence[Any], states: Array, times: Array) -> None:
    """Bake only the flexible parts present in the current chapter."""
    for ident in sorted(DYNAMIC):
        obj = objects[ident] if ident < len(objects) else None
        if obj is None:
            continue
        rows = states[:, ident]
        _visibility(obj, rows[:, 4] <= 0)
        if ident in BELTS:
            _belt(obj, ident == 335, rows)
            continue
        locations = np.array(obj.location) + 0.001 * rows[:, 1:4]
        if ident == 429:
            locations[:, 2] -= 0.001 * GROUND_DROP
        progress = rows[:, 5]
        if ident == 323:
            _tube(obj, rows[:, 8:10], rows[:, 10])
            if times[-1] >= TIE_START:
                _tie(times)
        elif ident == 425:
            # The spiral is stored in world coordinates, carriage end first.
            vertices = np.empty((len(obj.data.vertices), 3), "f")
            obj.data.vertices.foreach_get("co", vertices.ravel())
            wrapped = _bend_bundle(vertices * 1000) * 0.001
            obj.data.vertices.foreach_set("co", wrapped.astype("f").ravel())
            obj.data.update()
            if times[0] >= TIE_START and states[:, 323, 8:10].any():
                obj.shape_key_add(name="Neutral")
                for k, (offset, weight) in enumerate(_travel(states[:, 323, 8:10]), 1):
                    flex = _bend_bundle(vertices * 1000, offset) * 0.001
                    key = obj.shape_key_add(name=f"Travel {k:+d}", from_mix=False)
                    key.data.foreach_set("co", flex.astype("f").ravel())
                    _animate(key, "value", weight)
            _sweep(obj, progress)
        else:
            if ident == 430:
                locations[:] = GROUND_TAIL[-1] * 0.001
                progress = _ground_tip(obj, progress)
            elif ident not in (376, 429):
                progress = _lead(obj, ident, states, times, locations, progress)
            obj.data.bevel_factor_mapping_end = "SPLINE"
            _animate(obj.data, "bevel_factor_end", progress)
        _animate(obj, "location", locations)
