"""Native Blender details for the stylus and controller connections."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender.scene import tools
from hardware.blender.scene.api import bmesh


def mount_components(board: Any, cooler: Any) -> None:
    """The model groups surface-mount parts with the heatsink. Seat them with the PCB."""
    mesh = bmesh.new()
    try:
        mesh.from_mesh(cooler.data)
        components = [face for face in mesh.faces if face.material_index >= 2]
        bmesh.ops.delete(mesh, geom=components, context="FACES")
        sink = cooler.data.copy()
        mesh.to_mesh(sink)
        mesh.clear()
        mesh.from_mesh(cooler.data)
        hardware = [face for face in mesh.faces if face.material_index < 2]
        bmesh.ops.delete(mesh, geom=hardware, context="FACES")
        mesh.transform(board.matrix_world.inverted() @ cooler.matrix_world)
        offset = len(board.data.materials) - 2
        while len(sink.materials) > 2:
            board.data.materials.append(sink.materials.pop(index=2))
        for face in mesh.faces:
            face.material_index += offset
        mesh.from_mesh(board.data)
        mesh.to_mesh(board.data)
        cooler.data = sink
    finally:
        mesh.free()


def _return_spring(obj: Any) -> NDArray[np.float64]:
    """Wind the tapered spring between the housing and the retaining clip, in mm."""
    turns = np.linspace(0, 4.5, 433)[:, None]
    angle = 2 * np.pi * turns
    # Leave 5/8 of a turn flat at each seat so the coils clear at full stroke.
    lift = np.clip((turns - 0.625) / 3.25, 0, 1)
    wire = 0.24
    section = 2 * np.pi * np.arange(16) / 16
    radius = 6.06 - 2.58 * lift + wire * np.cos(section)
    z = 90.5 + wire + (10.5 - 2 * wire) * lift - wire * np.sin(section)
    x = radius * np.cos(angle)
    y = radius * np.sin(angle) - 7.5
    tools.loft(obj, np.stack((x, y, z), axis=-1))
    return np.broadcast_to(lift, radius.shape)


def stroke(obj: Any, index: int, distances: NDArray[np.float32]) -> None:
    """Compress the spring against its seat while the plunger follows the tip."""
    spring = _return_spring(obj).flat if index == 254 else None
    if not distances.any():
        return
    travel = 5.5  # mm
    obj.shape_key_add(name="Released")
    key = obj.shape_key_add(name="Screen contact")
    world = obj.matrix_world.copy()
    local = world.inverted()
    for i, point in enumerate(key.data):
        p = world @ point.co
        if spring is not None:
            p.z -= 0.001 * travel * spring[i]
        elif p.z > 0.09052 or p.z < 0.05849:
            p.z -= 0.001 * travel
        point.co = local @ p
    for j in tools.keyframes(distances):
        key.value = float(distances[j] / travel)
        key.keyframe_insert("value", frame=j + 1)
