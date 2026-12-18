"""Common Blender operations for the assembly scenes."""

from collections.abc import Sequence
from math import radians
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender.scene.api import bpy


def object_for(name: str, data: Any) -> Any:
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def material(
    name: str, rgb: tuple[float, float, float], metallic: float, roughness: float
) -> Any:
    """Create a Principled material from a scene-linear RGB color."""
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    inputs = mat.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = mat.diffuse_color
    inputs["Metallic"].default_value = metallic
    inputs["Roughness"].default_value = roughness
    return mat


def loft(
    obj: Any, rings: Sequence[NDArray[Any]] | NDArray[Any], *, solid: bool = True
) -> None:
    """Join successive rings in world mm, preserving the object's local animation."""
    vertices = np.asarray(rings).reshape(-1, 3)
    indices = np.arange(len(vertices)).reshape(len(rings), -1)
    around = np.roll(indices, -1, axis=1)
    strips = np.stack(
        (indices, around, np.roll(around, -1, axis=0), np.roll(indices, -1, axis=0)),
        axis=-1,
    )
    if solid:
        faces = strips[:-1].reshape(-1, 4).tolist()
        faces.extend((indices[0, ::-1].tolist(), indices[-1].tolist()))
    else:
        faces = strips.reshape(-1, 4).tolist()
    obj.modifiers.clear()
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata((vertices * 0.001).tolist(), [], faces)
    mesh.transform(obj.matrix_world.inverted())
    mesh.update()
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=radians(55))


def keyframes(values: NDArray[Any]) -> list[int]:
    """Keep both ends of a hold, omitting its identical interior frames."""
    rows = values.reshape(len(values), -1)
    changes = (rows[1:] != rows[:-1]).any(axis=1)
    return np.flatnonzero(np.r_[True, changes] | np.r_[changes, True]).tolist()


def animate(data: Any, channel: str, values: NDArray[Any]) -> None:
    """Set a constant once or key the changes of a scalar or vector property."""
    values = np.asarray(values)
    if np.all(values == values[0]):
        setattr(data, channel, values[0].tolist())
        return
    for i in keyframes(values):
        setattr(data, channel, values[i].tolist())
        data.keyframe_insert(channel, frame=int(i) + 1)


def visibility(obj: Any, hidden: NDArray[Any]) -> None:
    animate(obj, "hide_render", hidden)
    animate(obj, "hide_viewport", hidden)


def camera_view(scene: Any, *, textured: bool = False) -> None:
    """Open saved scenes on the camera with the lights and guides hidden."""
    scene.sync_mode = "FRAME_DROP"
    scene.camera.data.passepartout_alpha = 1
    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.camera = scene.camera
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_offset = (0, 0)
            space.region_3d.view_camera_zoom = 12
            space.overlay.show_overlays = False
            space.shading.type = "SOLID"
            space.shading.color_type = "TEXTURE" if textured else "MATERIAL"
            if textured:
                space.shading.light = "FLAT"
