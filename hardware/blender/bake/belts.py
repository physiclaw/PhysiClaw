"""Drive the GT2 belts with animated guide curves and Geometry Nodes."""

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender import paths
from hardware.blender.scene import tools
from hardware.blender.scene.api import bpy

Array = NDArray[Any]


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
    spline.points.add(paths.BELT_POINTS - 1)
    values = rows[:, 8:11]
    indices = tools.keyframes(values)
    last = None
    for index in indices:
        sample = tuple(float(x) for x in values[index])
        if sample != last:
            xyz = paths.route(upper, *sample) * 0.001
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


def _tooth_profile(obj: Any, upper: bool) -> tuple[str, float]:
    """Store the distance, width and height of each vertex in belt coordinates."""
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.matrix_world.identity()
    n = len(mesh.vertices) // 4
    xyz = np.empty((n, 4, 3), "f")
    mesh.vertices.foreach_get("co", xyz.ravel())
    period = np.abs(xyz[:13, 0, 0] - xyz[0, 0, 0])
    length = np.linalg.norm(np.diff(paths.route(upper, 0, 0, 0), axis=0), axis=1).sum()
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
    return attr.name, length


def build(obj: Any, upper: bool, rows: Array) -> None:
    """Animate the tooth profile along the moving path as each end is clamped."""
    # The stock meshes contain 13 sections per 2 mm tooth. Keep the CAD
    # profile, smooth normals, winding, pitch and material of every section.
    if (
        np.all(rows[:, 5] == 1)
        and np.all(rows[:, 6] == 1)
        and not rows[:, 8:].any()
        and not rows[:, 0].any()
    ):
        return
    attribute, length = _tooth_profile(obj, upper)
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
        tools.animate(out, "default_value", series)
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
        [(0, attribute)],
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
        start = (1 - first) * (paths.TAIL_LENGTH / length)
        stop = 1 - (1 - last) * (paths.TAIL_LENGTH / length)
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
                    (1, (paths.TAIL_LENGTH + span) / length),
                    (2, paths.TAIL_LENGTH / length),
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
