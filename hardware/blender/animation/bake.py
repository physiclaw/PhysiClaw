"""Build and light a self-contained Blender animation for one assembly operation."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
bpy = import_module("bpy")
mathutils = import_module("mathutils")
Matrix, Vector = mathutils.Matrix, mathutils.Vector
threads = import_module("threads")
tools = import_module("scene_tools")
scene = bpy.context.scene
chapters = import_module("chapters")


def configure() -> None:
    import_module("render").configure(scene)
    scene.render.fps = chapters.FPS
    scene.render.fps_base = 1
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    # During a fade, a ray can cross several pulley teeth and both flanges.
    scene.cycles.transparent_max_bounces = 24
    scene.cycles.sample_clamp_indirect = 3
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.969, 0.985, 1, 1)
    background.inputs["Strength"].default_value = 0.84
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.42
    scene.view_settings.gamma = 1.035
    scene.timeline_markers.clear()


def parts(visible: NDArray[np.bool_], *, bench: bool) -> list[Any]:
    names = import_module("parts").NAMES
    objects = [
        scene.objects[name] if show else None
        for name, show in zip(names, visible, strict=True)
    ]
    keep = set(objects)
    bpy.data.batch_remove(ids=[o for o in scene.objects if o not in keep])
    # Keep the bright zinc shoulders distinct from the pale work surface.
    if objects[1] is not None:
        metal = objects[1].active_material.node_tree.nodes["Principled BSDF"]
        color = metal.inputs["Base Color"]
        color.default_value = (*[x * 0.4446 for x in color.default_value[:3]], 1)
    for material in {
        slot.material for obj in objects if obj for slot in obj.material_slots
    }:
        nodes = material.node_tree.nodes
        # The woven stylus uses a separate fabric shader.
        if not nodes.get("Principled BSDF"):
            continue
        info = nodes.new("ShaderNodeObjectInfo")
        material.node_tree.links.new(
            info.outputs["Alpha"], nodes["Principled BSDF"].inputs["Alpha"]
        )
    # Keep the original brightness corrections on the remaining shared metals.
    if not bench:
        for name, gain in (
            ("Aluminium  |  Turned faces", 0.42),
            ("1020  |  Satin aluminium", 0.39),
            ("Solenoid  |  Zinc plated steel", 0.39),
        ):
            material = bpy.data.materials.get(name)
            if material:
                base = material.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
                base.default_value = (*[x * gain for x in base.default_value[:3]], 1)
        if objects[292] is not None:
            import_module("details").driver_headers(objects)
    import_module("studio_materials").apply(scene.objects, bpy.data.materials)
    return objects


def high_key_studio(cam: Any, corners: bool) -> Any:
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
        ("Socket fill", 1.85, 0.42, 0.34, (0, 0.04, 0.46)),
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
        light.location = Vector(xyz) + Vector((0, 0, -1))
        light.rotation_euler = (-Vector(xyz)).to_track_quat("-Z", "Y").to_euler()

    edge = bpy.data.lights.new("Cross holes", "AREA")
    # A broad source here softens the reflected stripe on the idlers.
    edge.energy, edge.size, edge.size_y = 1.95, 0.29, 0.60
    edge.shape = "RECTANGLE"
    strip = tools.object_for(edge.name, edge)
    strip.location = (-0.48, 0.18, 0.16)
    strip.rotation_euler = (
        Vector((0.38, -0.04, -0.12)).to_track_quat("-Z", "Y").to_euler()
    )
    if corners:
        # Slip a broad reflection down the deep recess as the socket comes
        # into view. Its centre stays just off the screw axis.
        card = bpy.data.lights.new("Recess softbox", "AREA")
        card.shape = "RECTANGLE"
        card.size, card.size_y = 0.16, 0.24
        lamp = tools.object_for(card.name, card)
        lamp.rotation_euler.x = np.pi
        for start, x, y in [(650, 0.242, -0.055), (857, 0.105, -0.1625)]:
            lamp.location = (x + 0.045, y + 0.025, -0.28)
            for dt, energy in [(0, 0), (30, 2.8), (45, 2.8), (63, 0)]:
                lamp.keyframe_insert("location", frame=start + dt)
                card.energy = energy
                card.keyframe_insert("energy", frame=start + dt)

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
    link(shadow.outputs["Color"], emission.inputs["Color"])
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


def animate(
    chapter_id: str,
    views: NDArray[np.float64],
    states: NDArray[np.float32],
    bounds: NDArray[np.float64],
    times: NDArray[np.float64],
) -> None:
    corners = chapter_id == chapters.CORNERS.id
    bench = corners or chapter_id == chapters.RAILS.id
    objects = parts(np.any(states[:, :, 4] > 0, axis=0), bench=bench)
    cam = tools.object_for("Assembly view", bpy.data.cameras.new("Assembly view"))
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.clip_start, cam.data.clip_end = 0.001, 5
    cam.rotation_mode = "QUATERNION"
    scene.camera = cam
    routing = import_module("routing") if times[-1] >= 30 else None
    dynamic = routing.DYNAMIC if routing else ()
    floor = high_key_studio(cam, corners)
    scene.frame_start, scene.frame_end = 1, len(views)
    for i, obj in enumerate(objects):
        if obj is None or i in dynamic:
            continue
        values = states[:, i]
        if i in (253, 254) and values[:, 0].max() > 0:
            import_module("details").stroke(obj, i, values[:, 0])
        base = obj.matrix_world.copy()
        pivot = Vector(bounds[i].mean(0) * 0.001)
        obj.rotation_mode = "QUATERNION"
        # Do not insert identical transforms on hundreds of already seated parts.
        if not bench and np.all(values == values[0]):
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
            if not bench:
                obj.rotation_quaternion.make_compatible(preceding)
            obj.hide_render = bool(row[4] <= 0)
            obj.hide_viewport = obj.hide_render
            obj.color[3] = float(row[4])
            if not bench and len(values) == 1:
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
                key.value = float(row[0]) / 4
                key.keyframe_insert("value", frame=frame)
    if routing is not None:
        routing.build(objects, states, times)
    for j, view in enumerate(views):
        frame = j + 1
        right, down, eye = [Vector(x) for x in view[:9].reshape(3, 3)]
        rot = Matrix((right, -down, eye)).transposed().to_quaternion()
        rot.make_compatible(cam.rotation_quaternion)
        cam.rotation_quaternion = rot
        cam.location = Vector(view[9:12] * 0.001) + eye
        cam.data.ortho_scale = float(view[-1]) * (16 / 9) * 0.001
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_quaternion", frame=frame)
        cam.data.keyframe_insert("ortho_scale", frame=frame)
        if not bench:
            # Give the phone bed room below the work surface during its approach.
            t = times[j]
            drop = min(1, max(0, min((t - 41.77) / 0.24, (46.06 - t) / 0.34)))
            grazing = max(0, 1 - max(0, eye.z - 0.1) / 0.24)
            floor.location.z = (
                -0.00001 - 0.145 * drop**2 * (3 - 2 * drop) - 0.04 * grazing**2
            )
            floor.hide_render = floor.hide_viewport = eye.z < 0.1
            for channel in ("location", "hide_render", "hide_viewport"):
                floor.keyframe_insert(channel, frame=frame)
            continue
        inverted = eye.z < 0
        floor.rotation_euler.x = np.pi if inverted else 0
        lift = 0.04 * max(0, 1 - max(0, abs(eye.z) - 0.1) / 0.24) ** 2
        floor.location.z = (
            0.0686 + lift if inverted else (-0.00001 if j >= 993 else 0.02199) - lift
        )
        floor.hide_render = abs(eye.z) < 0.1 or inverted != (
            corners and 545 <= j < 1029
        )
        for channel in ("location", "rotation_euler", "hide_render"):
            floor.keyframe_insert(channel, frame=frame)
    scene.frame_set(1)


def main() -> None:
    folder = Path(sys.argv[-1])
    configure()
    with np.load(folder / "poses.npz") as data:
        animate(
            folder.name, data["views"], data["states"], data["bounds"], data["times"]
        )
    if folder.name == chapters.OPENER.id:
        import_module("opener").build(scene, folder)
    # Opening the last chapter in Blender should show the complete machine.
    if folder.name == chapters.ASSEMBLY.id:
        scene.frame_set(scene.frame_end)
    tools.camera_view(scene)
    scene.render.filepath = "//../frames/" + folder.name + "/shot-"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(folder / "animation.blend"), compress=True, relative_remap=False
    )


if __name__ == "__main__":
    main()
