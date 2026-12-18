"""Native Blender details for the stylus and controller connections."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender.scene import tools
from hardware.blender.scene.api import bmesh, bpy


def driver_headers(objects: list[Any]) -> None:
    """Color the paired sockets and spacers on each stepper driver."""

    def plastic(name: str, rgb: tuple[float, float, float]) -> Any:
        mat = objects[292].active_material.copy()
        mat.name = name
        mat.diffuse_color = (*rgb, 1)
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (*rgb, 1)
        return mat

    # Keep the pale nylon and bare ground tip legible against the work surface.
    for finish, color in (
        ("Harness • Natural nylon", (0.33, 0.32, 0.286, 1)),
        ("Harness • Stranded bare copper", (0.48, 0.146, 0.041, 1)),
    ):
        mat = bpy.data.materials.get(finish)
        if mat:
            shader = mat.node_tree.nodes["Principled BSDF"]
            shader.inputs["Base Color"].default_value = color
    green = plastic("Driver socket · green", (0.017, 0.217, 0.083))
    for i in (292, 295, 298):
        obj = objects[i]
        obj.material_slots[0].link = "OBJECT"
        obj.material_slots[0].material = green
    if objects[326] is None:
        return
    red = plastic("Driver spacer · red", (0.37, 0.009, 0.016))
    for i in (326, 331):
        obj = objects[i]
        obj.data = obj.data.copy()
        obj.data.materials.append(red)
        # The two spacers share a mesh. Local +Y is the upper row in the
        # installed position. Preserve the original black plastic below it.
        for face in obj.data.polygons:
            face.material_index = int(face.center.y > 0)
    for board, cooler in ((324, 410), (329, 411)):
        _mount_components(objects[board], objects[cooler])


def _mount_components(board: Any, cooler: Any) -> None:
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
        for material in list(cooler.data.materials)[2:]:
            board.data.materials.append(material)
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
