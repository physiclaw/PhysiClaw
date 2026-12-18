"""Build the opening phone display and the matching closing card."""

from pathlib import Path
from typing import Any

import numpy as np

from hardware.blender.animation.handset import (
    CX,
    ICON_W,
    ICON_Y,
    PREVIEW_H,
    SCREEN,
    SCREEN_H,
    SCREEN_R,
    SCREEN_W,
    TOP,
)
from hardware.blender.scene import phone, tools
from hardware.blender.scene.api import bpy


def _panel(label: str, texture: Path, w: float, h: float, r: float, gain: float) -> Any:
    """Emissive panel with a packed UV texture and optional rounded glass."""
    verts = []
    for j, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for angle in np.linspace(j, j + 1, 32 if r else 1) * np.pi / 2:
            verts.append(
                (
                    x * (w / 2 - r) + r * np.cos(angle),
                    y * (h / 2 - r) + r * np.sin(angle),
                    0,
                )
            )
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata((np.array(verts) * 0.001).tolist(), [], [list(range(len(verts)))])
    uv = mesh.uv_layers.new()
    for i, (u, v, _) in enumerate(verts):
        uv.data[i].uv = (u / w + 0.5, v / h + 0.5)
    panel = tools.object_for(label, mesh)
    mat = bpy.data.materials.new(label)
    mat.use_nodes = True
    mat.cycles.emission_sampling = "NONE"
    mesh.materials.append(mat)
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    image = bpy.data.images.load(str(texture))
    image.pack()
    image.filepath = "//" + texture.name
    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-640, 220)
    tex.image = image
    tex.extension = "EXTEND"
    emission = nodes.new("ShaderNodeEmission")
    emission.location = (-360, 220)
    emission.inputs["Strength"].default_value = gain
    link(tex.outputs["Color"], emission.inputs["Color"])
    surface = nodes["Material Output"].inputs["Surface"]
    if not r:
        link(emission.outputs[0], surface)
    else:
        # A faint reflection of the descending tip gives the glass depth.
        glass = nodes.new("ShaderNodeBsdfAnisotropic")
        glass.location = (-360, -30)
        glass.inputs["Color"].default_value = (0.019, 0.022, 0.025, 1)
        glass.inputs["Roughness"].default_value = 0.105
        add = nodes.new("ShaderNodeAddShader")
        add.location = (-80, 220)
        link(emission.outputs[0], add.inputs[0])
        link(glass.outputs[0], add.inputs[1])
        link(add.outputs[0], surface)
    nodes.remove(nodes["Principled BSDF"])
    return panel


def end_card(scene: Any, work: Path) -> None:
    """Show only the crab and wordmark against the studio backdrop color."""
    bpy.data.batch_remove(ids=list(scene.objects))
    scene.view_settings.view_transform = "Standard"
    scene.render.dither_intensity = 0
    cam = tools.object_for("End card", bpy.data.cameras.new("End card"))
    cam.data.type = "ORTHO"
    # Leave a little bleed so antialiasing never samples the panel edges.
    cam.data.ortho_scale = 1.90
    cam.location.z = 2
    scene.camera = cam
    _panel("PhysiClaw.ai", work / "end.png", 1920, 1080, 0, 1)


def build(scene: Any, work: Path) -> None:
    """Install the phone and key the opening application in the saved scene."""
    phone.build()
    size = SCREEN_W, SCREEN_H, SCREEN_R
    home = _panel("PhysiClaw · Home", work / "home.png", *size, 3.4)
    icon = _panel(
        "PhysiClaw · Assembly",
        work / "icon.png",
        ICON_W,
        ICON_W,
        ICON_W * 0.24,
        3.4,
    )
    rails = _panel(
        "PhysiClaw · Frame rails", work / "rails.exr", SCREEN_W, PREVIEW_H, 0, 1
    )
    home.location = np.array(SCREEN) * 0.001
    icon.location = np.array([CX, ICON_Y, TOP + 0.005]) * 0.001
    for frame, scale in ((167, 1), (170, 0.9), (172, 0.9), (175, 1)):
        icon.scale = (scale, scale, 1)
        icon.keyframe_insert("scale", frame=frame)
    rails.location = (np.array(SCREEN) + (0, 0, 0.01)) * 0.001
    # The movie covers the wordmark and button as soon as the tip releases.
    for frame, hidden in ((1, True), (174, True), (175, False)):
        rails.hide_render = rails.hide_viewport = hidden
        rails.keyframe_insert("hide_render", frame=frame)
        rails.keyframe_insert("hide_viewport", frame=frame)
    for frame, near in ((1, 0.001), (182, 0.001), (204, 0.88)):
        scene.camera.data.clip_start = near
        scene.camera.data.keyframe_insert("clip_start", frame=frame)
    scene.frame_set(1)
