"""Shared camera and work surface for the film and inspection views."""

from math import pi
from typing import Any

from hardware.blender.animation.timeline import ContactFades
from hardware.blender.scene import tools
from hardware.blender.scene.api import Vector, bpy

DISTANCE = 1.0
BENCH_HEIGHT = -0.00001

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


def _fade_shadows(tree: Any, color: Any, fades: ContactFades) -> Any:
    """Fade the bench AO locally. Cycles' AO rays ignore material opacity."""
    if not fades:
        return color
    new, link = tree.nodes.new, tree.links.new
    position = new("ShaderNodeTexCoord").outputs["Object"]
    for footprint, alpha in fades:
        # Clamp to the footprint, then soften its boundary over 16 mm.
        nearest = position
        for operation, corner in zip(("MAXIMUM", "MINIMUM"), footprint, strict=True):
            clamp = new("ShaderNodeVectorMath")
            clamp.operation = operation
            link(nearest, clamp.inputs[0])
            clamp.inputs[1].default_value = (*corner, 0)
            nearest = clamp.outputs[0]
        distance = new("ShaderNodeVectorMath")
        distance.operation = "DISTANCE"
        link(position, distance.inputs[0])
        link(nearest, distance.inputs[1])
        fade = new("ShaderNodeMapRange")
        fade.interpolation_type = "SMOOTHSTEP"
        link(distance.outputs["Value"], fade.inputs["Value"])
        fade.inputs["From Max"].default_value = 0.016
        tools.animate(fade.inputs["To Min"], "default_value", alpha)
        mix = new("ShaderNodeMixRGB")
        link(fade.outputs["Result"], mix.inputs[0])
        mix.inputs[1].default_value = (1, 1, 1, 1)
        link(color, mix.inputs[2])
        color = mix.outputs[0]
    return color


def high_key_studio(scene: Any, cam: Any, fades: ContactFades) -> Any:
    """Attach the softboxes and backdrop to the camera and return the work surface."""
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.969, 0.985, 1, 1)
    background.inputs["Strength"].default_value = 0.84
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.42
    scene.view_settings.gamma = 1.035
    scene["assembly_lighting"] = "high-key"
    # A camera-relative softbox rig lets the camera travel below the work
    # without losing the rim of the slot or the sockets in the black heads.
    for name, power, size, length, xyz in [
        ("Key", 14, 0.84, 0.94, (-0.52, 0.49, 0.49)),
        ("Strip", 6.3, 0.19, 1.10, (0.59, 0.19, 0.15)),
        # Catch both slot edges without washing out either long rail.
        ("Rim", 2.4, 0.42, 0.41, (-0.43, 0.55, -0.21)),
        ("Right rim", 2.4, 0.42, 0.41, (0.43, 0.55, -0.21)),
        ("Fill", 3.25, 0.76, 0.48, (0.05, -0.56, 0.26)),
        ("Socket fill", 2.1, 0.42, 0.34, (0, 0.04, 0.46)),
        # A broad side reflection separates cross holes and recessed heads.
        ("Cross holes", 1.95, 0.29, 0.60, (-0.49, -0.04, 0.16)),
    ]:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = power
        if name == "Key":
            data.color = (1, 0.975, 0.945)
        elif name == "Strip":
            data.color = (0.94, 0.972, 1)
        data.shape = "RECTANGLE"
        data.size, data.size_y = size, length
        light = tools.object_for(name, data)
        light.parent = cam
        offset = Vector(xyz)
        light.location = offset + Vector((0, 0, -DISTANCE))
        light.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()

    mat = bpy.data.materials.new("Studio white • contact shadows")
    mat.cycles.emission_sampling = "NONE"
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 0.055
    # Preserve the grounding shadow as the seamless white approaches clipping.
    shadow = nodes.new("ShaderNodeGamma")
    shadow.inputs["Gamma"].default_value = 2
    link(ao.outputs["Color"], shadow.inputs["Color"])
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 3.35
    color = _fade_shadows(mat.node_tree, shadow.outputs["Color"], fades)
    link(color, emission.inputs["Color"])
    link(emission.outputs[0], nodes["Material Output"].inputs["Surface"])

    def plane(name: str) -> Any:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(
            [(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], [], [(0, 1, 2, 3)]
        )
        mesh.materials.append(mat)
        obj = tools.object_for(name, mesh)
        for kind in ("diffuse", "glossy", "transmission", "shadow", "volume_scatter"):
            setattr(obj, "visible_" + kind, False)
        return obj

    back = plane("Seamless sweep")
    back.parent = cam
    back.location.z = -2
    return plane("Work surface")


def frame_camera(camera: Any, target: Any, axis: Any, height: float) -> None:
    """Zoom without moving the camera-mounted lights relative to the subject."""
    camera.location = target * 0.001 + axis * DISTANCE
    render = bpy.context.scene.render
    camera.data.ortho_scale = height * 0.001 * render.resolution_x / render.resolution_y


def work_surface(
    floor: Any, eye_z: float, height: float = BENCH_HEIGHT, inverted: bool = False
) -> None:
    """Ease contact shadows away at grazing angles and hide the back of the bench."""
    sign = -1 if inverted else 1
    facing = sign * eye_z
    grazing = max(0, 1 - max(0, facing - 0.1) / 0.24)
    floor.rotation_euler.x = pi if inverted else 0
    floor.location.z = height - sign * 0.04 * grazing**2
    floor.hide_render = floor.hide_viewport = facing < 0.1


def set_view(camera: Any, name: str) -> None:
    """Reframe the orthographic camera on the finished assembly."""
    eye, target, height = VIEWS[name]
    axis = (Vector(eye) - Vector(target)).normalized()
    frame_camera(camera, Vector(target), axis, height)
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (
        (1, 0, 0, 0) if name == "overhead" else (-axis).to_track_quat("-Z", "Y")
    )
    # The webcam close-up looks up through the work surface.
    work_surface(bpy.context.scene.objects["Work surface"], axis.z)
