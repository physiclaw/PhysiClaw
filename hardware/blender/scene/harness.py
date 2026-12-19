"""Cable looms in installed world millimetres. Animation deforms the same paths."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender import paths
from hardware.blender.animation.timing import ease
from hardware.blender.scene import pcb, tools
from hardware.blender.scene.shapes import Components, part

Array = NDArray[Any]

# The PH nose extends 3.47 mm inward, leaving 0.08 mm at the motor face.
_PH_X = 72.05


def _unit(v: Array) -> Array:
    return np.asarray(v / np.linalg.norm(v, axis=1)[:, None])


def _controls(points: Array) -> tuple[Array, Array]:
    """Bisect adjacent spans, scaling each handle by a third of its chord."""
    delta = np.diff(points, axis=0)
    unit = _unit(delta)
    tangent = np.vstack([unit[0], _unit(unit[:-1] + unit[1:]), unit[-1]])
    scale = np.linalg.norm(delta, axis=1) / 3
    return points - tangent * np.r_[0, scale][:, None], points + tangent * np.r_[
        scale, 0
    ][:, None]


def _sample(points: Array, steps: Array, *, cardinal: bool = False) -> Array:
    if cardinal:
        # Catmull-Rom interpolation softens the bends at stripped wire ends.
        expanded = np.vstack([points[0], points, points[-1]])
        delta = (expanded[2:] - expanded[:-2]) / 6
        left, right = points - delta, points + delta
    else:
        left, right = _controls(points)
    spans = []
    for j, n in enumerate(steps):
        t = np.arange(n) / n
        u = 1 - t
        spans.append(
            np.column_stack([u**3, 3 * t * u * u, 3 * t * t * u, t**3])
            @ np.array([points[j], right[j], left[j + 1], points[j + 1]])
        )
    return np.vstack([*spans, points[-1]])


def _wire(
    name: str, material: str, points: Array, radius: float, resolution: int = 8
) -> Any:
    obj = part(name, "Harness • " + material, "CURVE")
    obj.location = points[0] * 0.001
    data = obj.data
    data.dimensions = "3D"
    data.bevel_depth = radius * 0.001
    data.bevel_resolution = 3
    data.resolution_u = resolution
    data.use_fill_caps = True
    spline = data.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    local = (points - points[0]) * 0.001
    left, right = _controls(local)
    for p, co, a, b in zip(spline.bezier_points, local, left, right, strict=True):
        p.handle_left_type = p.handle_right_type = "FREE"
        p.co, p.handle_left, p.handle_right = co, a, b
    return data


def _copper(name: str, guide: Array, steps: Array, radius: float) -> None:
    """One centre strand and six twisted filaments of the same gauge."""
    path = _sample(guide, steps, cardinal=True)
    data = _wire(name, "Stranded bare copper", path, radius, 3)
    tangent = _unit(np.gradient(path, axis=0))
    normal = _unit(np.cross(tangent, [0, 1, 0]))
    side = np.cross(tangent, normal)
    for j in range(6):
        angle = 2 * np.pi * (paths.lengths(path) / 4 + j / 6)
        offset = (
            2
            * radius
            * (normal * np.cos(angle[:, None]) + side * np.sin(angle[:, None]))
        )
        spline = data.splines.new("POLY")
        spline.points.add(len(path) - 1)
        coords = np.column_stack(
            [0.001 * (path - path[0] + offset), np.ones(len(path))]
        )
        spline.points.foreach_set("co", coords.astype("f").ravel())


def _wrap(
    name: str,
    frame: Callable[[Array], tuple[Array, Array, Array]],
    start: float,
    turns: int,
    pitch: float,
    radius: float,
    width: float,
) -> None:
    """Follow the bend at both edges of an eight-corner ribbon."""
    station = np.linspace(0, turns, turns * 28 + 1)
    theta = 2 * np.pi * station[:, None]
    half = width / 2
    section = [
        (-half, 0),
        (-half, 0.11),
        (-half + 0.08, 0.21),
        (-half + 0.29, 0.26),
        (half - 0.29, 0.26),
        (half - 0.08, 0.21),
        (half, 0.11),
        (half, 0),
    ]
    edges = []
    for along, depth in section:
        center, normal, side = frame(start + station * pitch + along)
        out = -np.sin(theta) * normal - np.cos(theta) * side
        edges.append(center + (radius + depth) * out)
    rings = np.stack(edges, axis=1)
    obj = part(name, "Harness • Graphite spiral sheath")
    tools.loft(obj, rings)
    obj.data.flip_normals()


def _bundle(station: Array) -> tuple[Array, Array, Array]:
    direction = paths.HOLDER - paths.CARRIAGE
    direction /= np.linalg.norm(direction)
    point, tangent = paths.sections(paths.stock_path(), station)
    xy = paths.CARRIAGE + point[:, :1] * direction
    normal = np.column_stack((-tangent[:, 1:] * direction, tangent[:, 0]))
    side = np.array([-direction[1], direction[0], 0])
    return np.column_stack((xy, point[:, 1])), normal, side


def _stylus(names: tuple[str, ...]) -> None:
    # Both coil leads approach the left pocket. Ground passes through the
    # right pocket before the three wires meet on the outside of the tube.
    entry = [
        [
            (-4.04, -3.5, 64.5),
            (-7, -3.66, 63),
            (-10.13, -3.81, 60.16),
            (-12.74, -2.66, 57.85),
            (-14.8, -2.05, 57.14),
            (-15.77, 0.2, 57.82),
            (-15.28, 3.86, 57.82),
            (-13.72, 5.07, 60.69),
            (-10.05, 5.63, 66.2),
            (-5.42, 6.05, 72),
            (-2.18, 6.36, 79.4),
            (0.03, 6.12, 88),
            (0.08, 5.99, 97),
            (0.23, 6.09, 100.75),
        ],
        [
            (-4.04, -11.5, 64.5),
            (-7, -11.34, 64.1),
            (-10.13, -8.29, 61.12),
            (-12.74, -5.08, 56.83),
            (-15.32, -2.05, 55.48),
            (-16.23, 0.2, 56.18),
            (-16.72, 4.34, 56.18),
            (-15.36, 6.67, 58.93),
            (-11.75, 7.21, 64.4),
            (-7.38, 6.93, 72),
            (-3.86, 6.36, 79.4),
            (-1.61, 6.12, 88),
            (-1.56, 5.99, 97),
            (-1.37, 6.09, 100.75),
        ],
        [
            (8.25, -2.21, 76.5),
            (9.35, -3.35, 74.52),
            (10.86, -3.92, 70.79),
            (13.25, -4.01, 63.35),
            (15.52, -2.4, 58.01),
            (16, 0.32, 56.99),
            (16, 3.96, 57.12),
            (14.58, 5.91, 59.38),
            (11.23, 6.42, 65.72),
            (8.19, 6.43, 72),
            (4.81, 6.29, 80),
            (2.62, 6.05, 87),
            (2.13, 6.02, 97),
            (2.04, 6.13, 100.85),
        ],
    ]
    tails = [
        [
            (-65.72, 180.33, 91),
            (-64.27, 183.65, 87.5),
            (-57.3, 188.8, 85.85),
            (-49, 190.65, 95.85),
            (-40, 190.65, 108.85),
            (-22, 189.7, 116.8),
            (3.5, 188, 116.8),
            (8.54, 187.7, 111),
            (8.54, 187.7, 104.4),
        ],
        [
            (-67.2, 180.33, 91),
            (-66.17, 185.35, 87.5),
            (-58.7, 190.2, 84.15),
            (-49, 192.35, 94.15),
            (-40, 192.35, 107.15),
            (-22, 191.3, 115.2),
            (-1.5, 189, 115.2),
            (3.46, 187.7, 111),
            (3.46, 187.7, 104.4),
        ],
        [
            (-64.05, 180.52, 91.1),
            (-62.06, 182.92, 82.81),
            (-62.1, 193.5, 77.25),
            (-65.26, 201.54, 72.53),
            (-70.11, 208.55, 69),
            (-78.02, 212.37, 69.42),
            (-87.11, 213.3, 73.2),
            (-92.26, 213.4, 79.05),
        ],
    ]
    # The lead animation deforms the tube span at knots 14 through 104, and
    # starts the strain relief at the first two free knots below the holder.
    center, normal, side = _bundle(np.linspace(1 / 32, 31 / 32, 91) * paths.TUBE_LENGTH)
    for i, (r, s) in enumerate(((2.64, 0), (2.35, 1.3), (2.35, -1.3))):
        path = np.vstack([entry[i], center + normal * r + side * s, tails[i]])
        _wire(
            names[426 + i], "Royal blue PVC" if i == 2 else "Vermilion PVC", path, 0.55
        )

    def jacket(station: Array) -> tuple[Array, Array, Array]:
        center, normal, side = _bundle(station)
        return center + 0.65 * normal, normal, side

    _wrap(names[425], jacket, 14, 38, 6, 2.83, 5.48)
    _copper(
        names[429],
        np.array(
            [
                (6.42, -0.01, 78.2),
                (6.92, -0.27, 78.05),
                (7.62, -1.18, 77.5),
                entry[2][0],
            ]
        ),
        np.array([5, 8, 9]),
        0.098,
    )
    _copper(
        names[430],
        np.array(
            [
                tails[2][-1],
                (-95.22, 213.39, 82.16),
                (-98.63, 213.83, 84.35),
                (-102.38, 214.15, 86.2),
                (-106.33, 213.71, 88.12),
            ]
        ),
        np.array([26, 24, 25, 26]),
        0.106,
    )


def _plugs(
    names: tuple[str, ...], index: int, side: int, z: float, terminal: float
) -> None:
    """Keyed six-position PH housing and the four-position board plug."""
    plug, pins = Components(), Components()
    x, y = side * _PH_X, 130.5
    plug.box(x - side * 0.045, y, z + 1.09, 6.85, 11.78, 0.48)
    plug.box(x - side * 1.625, y, z - 1.525, 3.69, 11.78, 1.35)
    plug.box(x + side * 3.06, y, z - 1.525, 0.64, 11.78, 1.35)
    for gap in (-5.805, -4, -2, 0, 2, 4, 5.805):
        w = 0.17 if abs(gap) > 5 else 0.56
        plug.box(x - side * 0.045, y + gap, z, 6.85, w, 1.7)
        plug.box(x + side * 1.48, y + gap, z - 1.525, 2.52, w, 1.35)
    back = x + side * 3.11
    plug.box(back, y, z + 1.505, 0.54, 12.6, 0.35)
    for d in (-1, 1):
        plug.box(back, y + d * 6.095, z - 0.435, 0.54, 0.41, 3.53)
        plug.box(back, y + d * 3.1217, z - 2.345, 0.54, 6.0078, 0.29)
        plug.box(x - side * 0.13, y + d * 4.1, z + 1.72, 6.05, 0.66, 0.82)
    # Positions 2 and 5 stay open. The four fitted terminals have folded
    # retention tabs visible through the windows under the housing.
    for offset in (-5.0, -1.0, 1.0, 5.0):
        for d in (-1, 1):
            pins.box(x - side * 0.41, y + offset, z + d * 0.43, 5.56, 1.152, 0.36)
            pins.box(x - side * 0.41, y + offset + d * 0.515, z, 5.56, 0.1, 0.68)
            pins.box(
                x + side * 1.615, y + offset + d * 0.42, z - 1.28, 1.81, 0.16, 1.34
            )
        pins.box(x + side * 1.645, y + offset, z - 2.02, 0.95, 1, 0.14)
    nylon = ["Connector  |  Natural nylon"]
    tin = ["PCB • Tin plating"]
    plug.build(names[index], nylon, 0.048, position=(x, y, z))
    pins.build(names[index + 1], tin, 0.019, position=(x, y, z))

    plug, pins = Components(), Components()
    x, y, z = -27, 190.1, terminal
    # The end walls grow outward to keep all four XH cavities 1.32 mm wide.
    plug.box(x - 1.4, y + 0.44, z, 1.1, 8.78, 9.5)
    plug.box(x + 1.4, y - 1.865, z, 1.1, 4.17, 9.5)
    plug.box(x + 1.4, y + 3.785, z, 1.1, 2.09, 9.5)
    for gap in (-4.61, -pcb.XH_PITCH, 0, pcb.XH_PITCH, 4.61):
        h = 0.28 if abs(gap) > 4 else 1.22
        plug.box(x, y + 0.44, z + gap, 1.7, 8.78, h)
        plug.box(x + 1.4, y + 1.48, z + gap, 1.1, 2.52, h)
    plug.box(x - 2.125, y + 4.56, z, 0.35, 0.54, 9.8)
    for d in (-1, 1):
        plug.box(x, y + 4.56, z + d * 4.825, 3.9, 0.54, 0.15)
        plug.box(x + 2.095, y + 4.56, z + d * 2.3797, 0.29, 0.54, 4.5798)
        plug.box(x - 2.34, y + 0.58, z + d * 4.025, 0.8, 7.5, 0.76)
    for offset in pcb.XH_PINS:
        for d in (-1, 1):
            pins.box(x + d * 0.465, y - 0.65, z + offset, 0.29, 6.04, 1.152)
            pins.box(x, y - 0.65, z + offset + d * 0.515, 0.68, 6.04, 0.1)
            pins.box(x + 1.155, y + 1.615, z + offset + d * 0.42, 1.09, 1.81, 0.16)
        pins.box(x + 1.77, y + 1.645, z + offset, 0.14, 0.95, 1)
    plug.build(names[index + 2], nylon, 0.048, position=(x, y, z))
    pins.build(names[index + 3], tin, 0.019, position=(x, y, z))


def _motor(names: tuple[str, ...], side: int) -> None:
    """Route a flat four-core cable along the back of the frame."""
    right = side > 0
    index, z, terminal = (
        (440, 41.9, pcb.MOTORS[0]) if right else (432, 37.9, pcb.MOTORS[1])
    )
    _plugs(names, index, side, z, terminal)
    # The wider right-hand loop crosses the frame under the electronics.
    if right:
        route = [
            (88.7, 137.5, 24.6),
            (83.2, 145.5, 15.7),
            (67.2, 154.6, 11),
            (37, 162, 10.7),
            (3, 167, 10.45),
            (-24.8, 173.6, 9.55),
            (-41, 180.9, 12.9),
            (-51.5, 193, 23.1),
            (-54.1, 204.3, 43.4),
            (-54.4, 209.9, 70.5),
            (-48.1, 211.8, 87.3),
            (-37, 210.5, 92.6),
            (-29.7, 206.7, 93.06),
        ]
    else:
        route = [
            (-89.5, 139.4, 21.7),
            (-88.9, 154.1, 11.3),
            (-86.2, 173.6, 7.6),
            (-77.8, 189.8, 10),
            (-61.2, 197.5, 14.1),
            (-48.6, 201.6, 25.4),
            (-44.3, 204.1, 44.4),
            (-43.4, 205.8, 57.5),
            (-39, 208, 71.6),
            (-32.3, 207.6, 78.25),
            (-28.38, 204.73, 79.39),
        ]
    knots = np.array(
        [
            ((_PH_X + 2.34) * side, 130.5, z),
            (78 * side, 130.5, z),
            (82.7 * side, 130.5, z - 0.41),
            (87.15 * side, 130.7, z - 2.7),
            (89.5 * side, 132.7, z - 7.1),
            *route,
            (-27, 201, terminal),
            (-27, 197, terminal),
            (-27, 192.32, terminal),
        ]
    )
    steps = np.maximum(
        6, np.ceil(np.linalg.norm(np.diff(knots, axis=0), axis=1) / 1.85).astype(int)
    )
    center = _sample(knots, steps)
    # Parallel transport keeps the ribbon flat around bends. Spread the
    # remaining twist between the two straight plug approaches.
    forward = _unit(np.gradient(center, axis=0))
    axis = np.empty_like(center)
    axis[0] = (0, -side, 0)
    for j in range(1, len(center)):
        turn = forward[j - 1] + forward[j]
        axis[j] = axis[j - 1] - turn * (axis[j - 1] @ forward[j]) / (turn @ forward[j])
    normal = np.cross(forward, axis)
    roll = np.arctan2(-normal[-1, 2], -axis[-1, 2])
    distance = paths.lengths(center)
    twist = roll * ease(distance, 13, distance[-1] - 20)[:, None]
    axis = axis * np.cos(twist) + normal * np.sin(twist)

    # Fan the wires out to the pin pitch. Green and blue cross at the
    # motor, with one above the other for insulation clearance.
    spread = ease(distance, distance[-1] - 15, distance[-1] - 4)
    offsets = (1.935 + (pcb.XH_PINS[-1] - 1.935) * spread)[:, None] * axis
    gather = ease(distance, 4.2, 17.6)[:, None]
    outer = (1 - gather) * 5 * axis + gather * offsets
    lift = 1.06 * np.sin(np.pi * gather) ** 0.6
    inner = -(1 - gather) * axis + gather * offsets / 3 + lift * np.cross(forward, axis)
    for j, (color, offset) in enumerate(
        zip(
            ("Charcoal", "Forest green", "Cobalt", "Cherry"),
            (outer, inner, -inner, -outer),
            strict=True,
        )
    ):
        _wire(names[index + 4 + j], color + " PVC", center + offset, 0.598, 4)


def build(names: tuple[str, ...]) -> None:
    _stylus(names)
    _motor(names, -1)
    _motor(names, 1)
