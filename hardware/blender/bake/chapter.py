"""Bake one chapter from the measured part library and the planned motion tracks."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender import chapters, parts
from hardware.blender.animation import timeline
from hardware.blender.animation.timing import ease
from hardware.blender.bake import details, display, routing
from hardware.blender.scene import motion_details, render, studio, threads, tools
from hardware.blender.scene.api import Matrix, Vector, bpy


def configure(scene: Any) -> None:
    render.configure(scene)
    scene.render.fps = chapters.FPS
    scene.render.fps_base = 1
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    # During a fade, a ray can cross several pulley teeth and both flanges.
    scene.cycles.transparent_max_bounces = 24
    scene.cycles.sample_clamp_indirect = 3
    scene.timeline_markers.clear()


def visible_parts(scene: Any, visible: NDArray[np.bool_]) -> list[Any]:
    objects = [
        scene.objects[name] if show else None
        for name, show in zip(parts.NAMES, visible, strict=True)
    ]
    keep = set(objects)
    bpy.data.batch_remove(ids=[o for o in scene.objects if o not in keep])
    for material in {
        slot.material for obj in objects if obj for slot in obj.material_slots
    }:
        nodes = material.node_tree.nodes
        if not nodes.get("Principled BSDF"):
            continue
        info = nodes.new("ShaderNodeObjectInfo")
        material.node_tree.links.new(
            info.outputs["Alpha"], nodes["Principled BSDF"].inputs["Alpha"]
        )
    for board, cooler in ((324, 410), (329, 411)):
        if objects[board] is not None:
            details.mount_components(objects[board], objects[cooler])
    return objects


def animate_parts(
    scene: Any,
    states: NDArray[np.float32],
    bounds: NDArray[np.float64],
    times: NDArray[np.float64],
) -> None:
    objects = visible_parts(scene, np.any(states[:, :, 4] > 0, axis=0))
    for motor, wheel in ((220, 240), (230, 243)):
        if states[:, wheel, 6].any():
            motion_details.couple_shaft(objects[motor], objects[wheel])
    has_routing = times[-1] >= 30
    for i, obj in enumerate(objects):
        if obj is None or (has_routing and i in routing.DYNAMIC):
            continue
        values = states[:, i]
        if i in (253, 254):
            details.stroke(obj, i, values[:, 0])
        base = obj.matrix_world.copy()
        pivot = Vector(bounds[i].mean(0) * 0.001)
        obj.rotation_mode = "QUATERNION"
        # Do not insert identical transforms on hundreds of already seated parts.
        if np.all(values == values[0]):
            values = values[:1]
        for j in tools.keyframes(values):
            row = values[j]
            frame = j + 1
            delta = Vector(row[1:4] * 0.001)
            axis = "XYZ"[int(row[7]) - 1]
            angle = float(row[6])
            if i == 246:
                axis, angle = "X", float(row[0])
            rotation = Matrix.Rotation(angle, 4, axis)
            preceding = obj.rotation_quaternion.copy()
            obj.matrix_world = (
                Matrix.Translation(pivot + delta)
                @ rotation
                @ Matrix.Translation(-pivot)
                @ base
            )
            obj.rotation_quaternion.make_compatible(preceding)
            obj.hide_render = bool(row[4] <= 0)
            obj.hide_viewport = obj.hide_render
            obj.color[3] = float(row[4])
            if len(values) == 1:
                continue
            for channel in (
                "location",
                "rotation_quaternion",
                "hide_render",
                "hide_viewport",
                "color",
            ):
                obj.keyframe_insert(channel, frame=frame)
            if i in threads.FOOT_SCREWS:
                key = obj.data.shape_keys.key_blocks["Free tip"]
                key.value = float(row[0]) / parts.FOOT_EXTENSION_MM
                key.keyframe_insert("value", frame=frame)
    if has_routing:
        routing.build(objects, states, times)


def animate_studio(
    scene: Any,
    views: NDArray[np.float32],
    times: NDArray[np.float64],
    fades: timeline.ContactFades,
) -> None:
    cam = tools.object_for("Assembly view", bpy.data.cameras.new("Assembly view"))
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.clip_start, cam.data.clip_end = 0.001, 5
    cam.rotation_mode = "QUATERNION"
    scene.camera = cam
    floor = studio.high_key_studio(scene, cam, fades)

    for j in tools.keyframes(views):
        view = views[j]
        frame = j + 1
        right, down, eye = [Vector(x) for x in view[:9].reshape(3, 3)]
        rot = Matrix((right, -down, eye)).transposed().to_quaternion()
        rot.make_compatible(cam.rotation_quaternion)
        cam.rotation_quaternion = rot
        studio.frame_camera(cam, Vector(view[9:12]), eye, float(view[-1]))
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_quaternion", frame=frame)
        cam.data.keyframe_insert("ortho_scale", frame=frame)

    # The bench can move while the camera holds still. Support the bare rails,
    # turn over with the frame, then lower the bench for the incoming phone bed.
    corner = chapters.CORNERS.times()
    inverted = (corner[545] <= times) & (times < corner[1029])
    drop = ease(times, 41.75, 41.95) - ease(times, 45.659, 45.999)
    height = studio.BENCH_HEIGHT - 0.145 * drop
    height[times < corner[993]] = 0.02199
    height[inverted] = 0.0686
    eye_z = views[:, 8]
    for j in tools.keyframes(np.column_stack((eye_z, height, inverted))):
        studio.work_surface(floor, float(eye_z[j]), height[j], inverted[j])
        floor.keyframe_insert("location", index=2, frame=j + 1)
        floor.keyframe_insert("rotation_euler", index=0, frame=j + 1)
        floor.keyframe_insert("hide_render", frame=j + 1)
        floor.keyframe_insert("hide_viewport", frame=j + 1)


def _assembly(scene: Any, folder: Path) -> None:
    """Apply the chapter tracks to the open parts.blend."""
    with np.load(folder / "poses.npz") as data:
        times = data["times"]
        scene.frame_start, scene.frame_end = 1, len(times)
        states, bounds = data["states"], data["bounds"]
        animate_parts(scene, states, bounds, times)
        fades = timeline.contact_fades(states, bounds)
        animate_studio(scene, data["views"], times, fades)
    scene.frame_set(1)
    if folder.name == chapters.OPENER.id:
        display.build(scene, folder)
    # Open the camera-mount chapter on the complete machine.
    if folder.name == chapters.ASSEMBLY.id:
        scene.frame_set(scene.frame_end)


def bake(folder: Path) -> None:
    """Save a self-contained Blender scene for one chapter."""
    scene = bpy.context.scene
    card = folder.name == chapters.END_CARD.id
    scene["end_card"] = card
    configure(scene)
    if card:
        scene.frame_start, scene.frame_end = 1, chapters.END_CARD.frames
        display.end_card(scene, folder)
    else:
        _assembly(scene, folder)
    tools.camera_view(scene, textured=card)
    scene.render.filepath = "//../frames/" + folder.name + "/shot-"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(folder / "animation.blend"), compress=True, relative_remap=False
    )
