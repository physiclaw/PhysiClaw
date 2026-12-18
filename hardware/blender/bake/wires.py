"""Animate the stylus leads, ground connection, motor wiring and USB cable."""

from math import pi
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from hardware.blender import paths
from hardware.blender.animation.timing import ease
from hardware.blender.bake import tube
from hardware.blender.parts import CAMERA_LEAD
from hardware.blender.scene import tools
from hardware.blender.scene.api import Vector, bpy

Array = NDArray[Any]


class Splice(NamedTuple):
    length: float  # Stock lead to the middle of the joint, in mm.
    trim: float
    sleeve: float
    contact: float
    cover: float
    sealed: float


GROUND = 428
CONTACT = 429
FREE_END = 430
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
MOTORS = (*range(436, 440), *range(444, 448))
LEADS = (CAMERA_LEAD, *COIL, GROUND, CONTACT, FREE_END, *MOTORS)


def _controls(obj: Any) -> Array:
    """Return each Bézier knot and its two handles in millimetres."""
    points = obj.data.splines[0].bezier_points
    return np.array([(p.co, p.handle_left, p.handle_right) for p in points]) * 1000


def _samples(ctrl: Array, resolution: int) -> Array:
    t = np.arange(resolution) / resolution
    u = 1 - t
    basis = np.column_stack((u**3, 3 * u**2 * t, 3 * t**2 * u, t**3))
    spans = np.stack((ctrl[:-1, 0], ctrl[:-1, 2], ctrl[1:, 1], ctrl[1:, 0]), axis=1)
    points = (basis @ spans).reshape(-1, 3)
    return np.vstack((points, ctrl[-1, 0]))


def _shape(obj: Any, label: str, ctrl: Array, weight: Array) -> None:
    if not weight.any():
        return
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name=label, from_mix=False)
    for p, (co, left, right) in zip(key.data, ctrl * 0.001, strict=True):
        p.co, p.handle_left, p.handle_right = co, left, right
    tools.animate(key, "value", weight)


def _bench(ctrl: Array, distance: Array) -> Array:
    """Bend stock leads up on the bench so both joints are in plain sight."""
    turn = np.minimum(distance / 12, pi / 2)
    line: Array = np.zeros_like(ctrl)
    line[:, :, 0] = -12 * np.sin(turn)
    line[:, :, 2] = 12 * (1 - np.cos(turn)) + np.maximum(0, distance - 6 * pi)
    line += ease(distance, 100, 155)[:, :, None] * (ctrl - line)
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
            tools.visibility(obj, (times < start) | (times >= splice.sealed))
            tools.animate(obj, "location", xyz + np.asarray(offset)[..., None] * up)
            return obj

        copper = "Harness • Stranded bare copper"
        piece("Stripped end", copper, 0.32, STRIP, -STRIP / 2, splice.trim + 0.039)
        start = splice.contact - 0.052
        gap = 32 * (1 - ease(times, start, splice.contact))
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
        flow = ease(times, splice.contact, splice.contact + 0.047)
        tools.animate(
            solder,
            "scale",
            np.column_stack((np.ones((len(times), 2)), flow)),
        )
    if times[-1] < splice.sleeve:
        return
    insulation = _sleeve(
        label + " • Insulation", "Harness • Heat shrink", 0.89, 0.68, 5.2
    )
    tools.visibility(insulation, (times < splice.sleeve) | (opacity <= 0))
    tools.animate(
        insulation, "color", np.column_stack((np.ones_like(locations), opacity))
    )
    slide = 10 - 18 * ease(times, splice.sleeve + 0.017, splice.sleeve + 0.067)
    slide += 8 * ease(times, splice.cover, splice.sealed - 0.026)
    radius = 1 - 0.21 * ease(times, splice.sealed - 0.026, splice.sealed)
    tools.animate(insulation, "location", xyz + slide[:, None] * up)
    tools.animate(insulation, "rotation_quaternion", rotation)
    tools.animate(
        insulation, "scale", np.column_stack((radius, radius, np.ones_like(times)))
    )


def _ground_tip(obj: Any, progress: Array) -> Array:
    """Align the first few mm of the original stranded copper with the insulation."""
    strand = _samples(_controls(obj), obj.data.resolution_u)
    lengths = paths.lengths(strand)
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
    tools.visibility(tip, length <= 0)
    xyz = end.copy()
    xyz[:, 2] += 0.001 * (lift - length / 2)
    tools.animate(tip, "location", xyz)
    scale = np.ones_like(xyz)
    scale[:, 2] = length / SPINDLE_STRIP
    tools.animate(tip, "scale", scale)


def _installed_path(ident: int, ctrl: Array, distance: Array) -> Array:
    """Bend each lead clear of the housing screws and align the ground contact."""
    coil = ident in COIL
    start, center, stop = {426: (22, 48, 65), 427: (29, 55, 72), GROUND: (31, 57, 73)}[
        ident
    ]
    bend = ease(distance, start, center) - ease(distance, center, stop)
    routed = ctrl.copy()
    routed[:, :, 0] += (-4.7 if coil else 2.8) * bend
    if not coil:
        # Start the insulation 1 mm along the copper bend from the seam.
        # Blend back into the stock bend before the lower inlet.
        sleeve_offset = np.array([-1.08, 1.65, 1.39 - GROUND_DROP])
        routed += (1 - ease(distance, 0, 17))[:, :, None] * sleeve_offset
    return routed


def _tied_path(ident: int, routed: Array, origin: Array) -> Array:
    """Follow the tube over the arch, then turn toward the board below the tie."""
    tied = routed.copy()
    tied[14:105] = tube.bend_bundle(routed[14:105] + origin) - origin
    # Gather the leads side by side down the boss and round them out
    # below the band. Knot 107 starts the run towards the controller.
    x = {426: -65, 427: -66.25, GROUND: -63.75}[ident]
    tied[105] = (
        np.array([x, 181.65, 81]) - origin + [[0, 0, 0], [0, 0, 10.7], [0, 0, -6]]
    )
    tied[106] = np.array([x, 186.65, 68]) - origin + [[0, 0, 0], [0, -5, 0], [0, 5, 0]]
    if ident in COIL:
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
    return tied


def _lead(
    obj: Any, ident: int, states: Array, times: Array, locations: Array, progress: Array
) -> Array:
    """Native Bézier leads. Leave the wire straight where a plug grips it."""
    rows = states[:, ident]
    coil = ident in COIL
    ctrl = _controls(obj)
    res = obj.data.resolution_u
    points = _samples(ctrl, res)
    arc = paths.lengths(points)
    total = arc[-1]
    # Measure both the knots and handles, so offsets blend smoothly.
    distance = arc[::res, None] + np.linalg.norm(ctrl - ctrl[:, :1], axis=2) * [
        0,
        -1,
        1,
    ]
    if coil or ident in MOTORS:
        axis, throw, lock, reach = (2, 7, 6, 26) if coil else (1, 20, 10, 62)
        weight = rows[:, 8 + axis] / throw * ease(progress, 0.81, 0.985)
        seated = ctrl.copy()
        seated[:, :, axis] += throw * ease(distance, total - reach, total - lock)
        if coil:
            # Space the raised bends apart without shifting the two vertical
            # tips. The longer lead runs above the shorter one.
            seated[-3, :, 2] += 0.8 if ident == 426 else -0.8
        _shape(obj, "Mate terminal", seated, weight)
    if ident in MOTORS:
        return progress

    # Bend the loose ends into the inlet without breaking contact at the coil.
    routed = _installed_path(ident, ctrl, distance)
    feed_start, bend_start = 38.193, 38.227
    installed = ease(times, bend_start, 38.275)
    _shape(obj, "Clear mounting screws", routed, installed)
    # Blender trims by the length of the deformed spline. Match stations
    # on the original curve so the tips stop just outside the openings.
    active = _samples(routed, res)
    deformed = paths.lengths(active)
    result: Array = np.interp(progress * total, arc, deformed) / deformed[-1]
    if times[-1] >= 50.166:
        # Sweep the free leads around the tube in the same cross section as
        # the spiral. Keep the bench work and the later connector ends intact.
        origin = np.array(obj.location) * 1000
        tied = _tied_path(ident, routed, origin)
        fit = ease(times, 50.166, 50.225)
        _shape(obj, "Follow PTFE support", ctrl + tied - routed, fit)
        # Once tied, the short leads follow the carriage, the arc follows
        # the tube and the controller ends stay seated in the terminals.
        if times[0] >= tube.TIE_START:
            travel_xy = states[:, tube.SUPPORT, 8:10]
            for k, (shift, weight) in enumerate(tube.travel_samples(travel_xy), 1):
                flex = ctrl.copy()
                flex[:14, :, :2] += shift
                flex[14:105] += (
                    tube.bend_bundle(routed[14:105] + origin, shift)
                    - origin
                    - tied[14:105]
                )
                _shape(obj, f"Travel {k:+d}", flex, weight)
        # Fan the tips out above the opening until the camera settles.
        clear = fit - ease(times, 50.5, 50.52)
        if clear.any():
            tip = distance[13:24] - distance[13, 0]
            lean = (tied[13, 0, 0] + origin[0]) * 0.055
            loose = tied[13, 0] + tip[:, :, None] * [lean, -0.13, 0.98]
            free = ctrl.copy()
            free[13:24] += (loose - tied[13:24]) * (1 - ease(tip, 18, 26))[:, :, None]
            _shape(obj, "Clear socket", free, clear)
        lengths = paths.lengths(_samples(tied, res))
        # Traverse the lengthened exit bend at the same speed as the arch.
        # Map the loose tail as one span so its speed follows the new curve.
        end = np.arange(106 * res, len(arc)) if coil else [106 * res, len(arc) - 1]
        stations = np.r_[0 : 14 * res + 1, end]
        travel = progress * total
        if coil:
            # Include the copper in the same continuous reveal as the lead.
            travel += SPINDLE_STRIP * ease(progress, 0.9, 1)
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
        _shape(obj, "Prepare on bench", bench, 1 - installed)
        straight = _samples(bench, res)
        straight_arc = paths.lengths(straight)
        splice = COIL[ident]
        at = splice.length
        stock = 58 - (58 - at + STRIP) * ease(times, splice.trim, splice.trim + 0.039)
        stock = np.where(times < splice.sealed, stock, BENCH_LENGTH)
        # Draw the long section back first, while the camera moves in.
        # Keep the wire at its full diameter throughout the bend.
        loose = np.interp(stock, arc, straight_arc) / straight_arc[-1]
        feed = ease(times, feed_start, 38.254)
        result = loose * (1 - feed) + result * feed

        def joint_ends(path: Array, lengths: Array) -> Array:
            pos = np.interp(at, arc, lengths)
            return np.array(
                [np.interp([pos - 2, pos + 2], lengths, x) for x in path.T]
            ).T

        joints = np.where(
            installed[:, None, None] > 0.5,
            joint_ends(active, deformed),
            joint_ends(straight, straight_arc),
        )
        if times[0] >= tube.TIE_START:
            joints[:, :, :2] += states[:, tube.SUPPORT, None, 8:10]
        alpha = rows[:, 4]
        tools.animate(obj, "color", np.column_stack((np.ones_like(locations), alpha)))
        # The heat shrink travels with the prepared lead, then reappears
        # only after the wire reaches the splice on the rear of the holder.
        sleeve = np.where(
            times < bend_start,
            alpha * (1 - ease(times, feed_start, 38.22)),
            ease(progress * total, at + 2.6, at + 6),
        )
        _joint(ident, times, locations, joints, sleeve)
    return result


def build(obj: Any, ident: int, states: Array, times: Array) -> None:
    """Reveal the curve by length, keeping the ground contact and free tip aligned."""
    rows = states[:, ident]
    locations = np.array(obj.location) + 0.001 * rows[:, 1:4]
    progress = rows[:, 5]
    if ident == CONTACT:
        locations[:, 2] -= 0.001 * GROUND_DROP
    elif ident == FREE_END:
        locations[:] = GROUND_TAIL[-1] * 0.001
        progress = _ground_tip(obj, progress)
    elif ident != CAMERA_LEAD:
        progress = _lead(obj, ident, states, times, locations, progress)
    obj.data.bevel_factor_mapping_end = "SPLINE"
    tools.animate(obj.data, "bevel_factor_end", progress)
    tools.animate(obj, "location", locations)
