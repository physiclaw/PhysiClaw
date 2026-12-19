"""Guide seals, stepper laminations and rotating drive shafts."""

from typing import Any

import numpy as np

from hardware.blender.scene import tools
from hardware.blender.scene.api import bmesh
from hardware.blender.scene.shapes import part

WIPER_SEAM = 19.15  # mm from the centre of the carriage
SHAFT_BASE = 0.0095
SHAFT_GAP = 0.00002
SHAFT_CUTOFF = SHAFT_BASE + SHAFT_GAP / 2


def shaft(bm: Any) -> None:
    """Separate the D-shaft at the face of the motor mounting boss."""
    # Break the leading edge of the shaft, including the milled flat.
    chamfer = 0.00018
    tip = max(bm.faces, key=lambda f: f.calc_center_median().z)
    for v in tip.verts:
        v.co.z -= chamfer
    bmesh.ops.inset_individual(bm, faces=[tip], thickness=chamfer, depth=chamfer)
    rim = [
        edge
        for edge in bm.edges
        if all(
            abs(v.co.z - SHAFT_BASE) < 1e-7 and v.co.xy.length < 0.005
            for v in edge.verts
        )
    ]
    bmesh.ops.split_edges(bm, edges=rim)
    boundary = [e for e in bm.edges if e.is_boundary]
    for face in bmesh.ops.holes_fill(bm, edges=boundary)["faces"]:
        # Leave a hairline gap at the seat so the caps never coincide.
        if face.normal.z < 0:
            face.material_index = 4
            for v in face.verts:
                v.co.z += SHAFT_GAP
        else:
            _bearing(bm, face)
    bm.normal_update()


def _bearing(bm: Any, seat: Any) -> None:
    """Recess the shield and the two races into the mounting boss."""
    # The socket shifts the motor axis 2 mm from the mesh origin along Y.
    for v in seat.verts:
        v.co.x *= 7.2 / 2.5
        v.co.y = 0.002 + (v.co.y - 0.002) * 7.2 / 2.5
    # Radial width, change in height (mm), material slot.
    for width, rise, slot in (
        (0.25, -0.24, 0),
        (0.82, 0, 5),
        (0.19, -0.19, 0),
        (2.10, 0, 6),
        (0.18, 0.43, 0),
    ):
        ring = bmesh.ops.inset_individual(
            bm, faces=[seat], thickness=width * 0.001, depth=rise * 0.001
        )
        for face in ring["faces"]:
            face.material_index = slot
    seat.material_index = 5


def couple_shaft(body: Any, pulley: Any) -> None:
    """Turn the shaft flat with the pulley while the housing stays fixed."""
    hook = body.modifiers.new("Drive shaft", "HOOK")
    hook.object = pulley
    hook.matrix_inverse = pulley.matrix_world.inverted() @ body.matrix_world
    hook.vertex_indices_set(
        [v.index for v in body.data.vertices if v.co.z > SHAFT_CUTOFF]
    )


def carriage(bm: Any) -> None:
    """Form a wiper in the outer 0.8 mm of each 5 mm MGN9H end cap."""
    # The end faces sit at ±19.95 mm. Cut a shallow seam into the exposed
    # perimeter only, retaining the CAD rail clearance and lubrication ports.
    for end in (-1, 1):
        for x in (WIPER_SEAM - 0.1, WIPER_SEAM, WIPER_SEAM + 0.1):
            outer = [
                edge
                for edge in bm.edges
                if all(abs(v.co.y) > 0.009 for v in edge.verts)
            ]
            bmesh.ops.bisect_plane(
                bm,
                geom=outer + bm.faces[:],
                plane_co=(end * x * 0.001, 0, 0),
                plane_no=(1, 0, 0),
            )
    for v in bm.verts:
        x, y, z = v.co * 1000
        if abs(abs(x) - WIPER_SEAM) < 0.001:
            if abs(y) > 9.8:
                v.co.y *= 9.82 / 9.9
            if z > 3.5:
                v.co.z -= 0.00008
    bm.normal_update()


def motor_stack(name: str, x: float, z: float) -> None:
    """Wrap the 42 mm motor body and its four 5 mm chamfers in one stack."""
    # The rolled rims retain the original end-cap envelope. Between them
    # the half-millimetre sheets stand just below the motor's printed label.
    rim = [(10.15, -0.02), (10.08, 0.11), (9.72, 0.11), (9.6, 0.015)]
    profile = [(-height, relief) for height, relief in rim]
    for base in np.arange(-9.5, 9.5, 0.5):
        profile.extend([(base, 0.015), (base + 0.05, 0.055), (base + 0.45, 0.055)])
    profile.append((9.5, 0.015))
    profile.extend(reversed(rim))

    half = np.array([(21, 16), (16, 21), (-16, 21), (-21, 16)])
    outline = np.vstack((half, -half))
    rings = [
        np.column_stack((outline + np.sign(outline) * relief, np.full(8, height)))
        for height, relief in profile
    ]
    obj = part(name, "Motor  |  Laminations")
    tools.loft(obj, rings, solid=False)
    obj.data.shade_flat()
    obj.location = np.array((x, 130.5, z)) * 0.001
