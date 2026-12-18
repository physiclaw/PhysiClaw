"""Build the opening phone display and the matching closing card."""

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from hardware.blender.animation.handset import (
    CRAB,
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

BRAND = """<g transform="translate(-180 0)">@CRAB@</g>
  <text x="0" y="332" text-anchor="middle" font-family="Adwaita Sans,sans-serif" font-size="137"
    font-weight="700" letter-spacing="-2" fill="#18181b">PhysiClaw<tspan
    font-weight="600" fill="#d4511a">.ai</tspan></text>"""

DISPLAY = {
    "end": f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="3840" height="2160">
  <rect width="1920" height="1080" fill="#f3f5f5"/>
  <g transform="translate(960 336)">{BRAND}</g>
</svg>
""",
    "home": f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 2868" width="1320" height="2868">
  <rect width="1320" height="2868" fill="#fff"/>
  <!-- Physical camera cutout. The rest of the display is full screen. -->
  <rect x="472" y="42" width="376" height="110" fill="#020307" rx="55"/>
  <circle cx="790" cy="97" r="26" fill="#0b1018"/>
  <circle cx="790" cy="97" r="16" fill="#080e14"/>
  <circle cx="798" cy="91" r="6" fill="#193152"/>
  <!-- Center the crab above its wordmark, leaving room for the tools button. -->
  <g transform="translate(660 1426)">{BRAND}</g>
</svg>
""",
    "icon": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="-165 -165 330 330" width="660" height="660">
  <rect x="-165" y="-165" width="330" height="330" fill="black"/>
  <!-- Screwdriver behind the open-end wrench. -->
  <g transform="rotate(-45)" fill="white">
    <path d="M-16-133H16L22-96 12-79V28H-12V-79L-22-96Z"/>
    <path d="M-27 21H27Q38 21 38 32V38L31 47V107A31 31 0 0 1-31 107V47L-38 38V32Q-38 21-27 21Z"/>
    <path d="M0 62V109" fill="none" stroke="black" stroke-width="10" stroke-linecap="round"/>
  </g>
  <g transform="rotate(45)" fill="white">
    <path d="M0-51V60" stroke="black" stroke-width="64"/>
    <path d="M-20-38A52 52 0 0 1-26-131Q-21-134-21-128V-87L0-73 21-87V-128Q21-134 26-131A52 52 0 0 1 20-38V77A34 34 0 1 1-20 77Z"/>
    <circle cy="104" r="13" fill="black"/>
  </g>
</svg>
""",
}


def _texture(name: str, work: Path) -> Path:
    """Rasterize the local vector layers, including the manual's crab mark."""

    svg = DISPLAY[name]
    if "@CRAB@" in svg:
        mark = CRAB.read_text(encoding="utf-8").split(">", 1)[1].rsplit("</svg>", 1)[0]
        svg = svg.replace("@CRAB@", mark)
    if name == "home":
        # Compensate for the bright OLED under the studio AgX transform.
        # This value renders as the manual's #d4511a on the white screen.
        svg = svg.replace("#d4511a", "#6e240c")
    path = work / f"{name}.png"
    subprocess.run(["rsvg-convert", "-o", path], input=svg.encode(), check=True)
    return path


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
    _panel("PhysiClaw.ai", _texture("end", work), 1920, 1080, 0, 1)


def build(scene: Any, work: Path) -> None:
    """Install the phone and key the opening application in the saved scene."""
    phone.build()
    size = SCREEN_W, SCREEN_H, SCREEN_R
    home = _panel("PhysiClaw · Home", _texture("home", work), *size, 3.4)
    icon = _panel(
        "PhysiClaw · Assembly",
        _texture("icon", work),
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
