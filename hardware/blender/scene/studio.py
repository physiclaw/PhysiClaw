"""Inspection views of the finished assembly with the animation's softbox rig."""

from importlib import import_module
from typing import Any

bpy = import_module("bpy")
Vector = import_module("mathutils").Vector

# Eye, focus point and frame height in millimetres. Use the eye only to set
# direction, so the camera-mounted lights stay one metre from their subject.
Point = tuple[float, float, float]
VIEWS: dict[str, tuple[Point, Point, float]] = {
    "stylus": ((5, -228, 145), (0, -6, 76), 106),
    "controller": ((-92, 453, 117), (-20, 178, 59), 157),
    "belts": ((264, 7, 220), (102, 124, 85), 110),
    "overhead": ((8, 22, 855), (8, 22, 0), 467),
    "camera": ((211, -308, 103), (48, -21, 207), 128),
    "rear": ((490, 569, 415), (0, 17, 68), 424),
    "right": ((498, -499, 465), (13, -7, 70), 448),
    "ground": ((76, -110, 84), (4, -4, 69), 86),
    "rail": ((-535, -160, 226), (-74, 4, 39), 325),
    "motor-plug": ((-93, 78, 71), (-78.6, 129.9, 36.5), 32),
    "pcb-plugs": ((-158, 312, 131), (-32, 193, 85.2), 41),
    "tip": ((-40, -53, 69), (-1.936, -9.702, 49.207), 18),
}


def set_view(camera: Any, name: str) -> None:
    """Reframe the orthographic camera on the finished assembly."""
    eye, target, height = VIEWS[name]
    axis = (Vector(eye) - Vector(target)).normalized()
    camera.location = Vector(target) * 0.001 + axis
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (
        (1, 0, 0, 0) if name == "overhead" else (-axis).to_track_quat("-Z", "Y")
    )
    scene = bpy.context.scene
    render = scene.render
    camera.data.ortho_scale = height * 0.001 * render.resolution_x / render.resolution_y
    # The webcam close-up looks up through the work surface.
    floor = scene.objects.get("Work surface")
    if floor is not None:
        floor.hide_render = floor.hide_viewport = axis.z < 0.1
