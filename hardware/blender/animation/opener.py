"""Chapter 01. Follow a physical tap into the first shot of the assembly guide."""

import subprocess
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING or __package__:
    from hardware.blender.animation import handset
else:
    import handset

ROOT = Path(__file__).resolve().parent
CRAB = ROOT.parents[1] / "documents/assets/icon/crab.svg"
ICON_Y = handset.CY + (0.5 - 1224 / 2868) * handset.SCREEN_H
ICON_W = handset.SCREEN_W * 288 / 1320
# The first frame of chapter 02 fills the width of the phone on release.
PREVIEW_Y = handset.CY
PREVIEW_W = handset.SCREEN_W
PREVIEW_H = PREVIEW_W * 9 / 16
Array = NDArray[np.float64]


def tracks(
    time: Array, bounds: Array, assembled: float
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Frame the whole machine first. Keep the camera steady for the stroke."""
    from hardware.blender.animation import camera, demo_motion, middle

    states = demo_motion.poses(time, bounds, handset.CX, ICON_Y, handset.TOP, assembled)
    # Each move interpolates the magnification geometrically. All targets
    # below are on the bed, so the phone stays still as the angle changes.
    start = np.array([5, 34, 51, 427, 26, 35])
    close = np.array([handset.CX, handset.CY - 2, handset.TOP + 2, 68, 3, 53])
    rails = np.array([handset.CX, PREVIEW_Y, handset.TOP, PREVIEW_H, 0, 90])
    # Start as the plunger clears the rails. Finish on the cut since 02
    # already holds the wide view for half a second.
    params = np.tile(start, (len(time), 1)).astype(float)
    for a, b, t0, t1 in [
        (start, close, 1.2, 6.45),
        (close, rails, 8.0, time[-1]),
    ]:
        fraction = middle.ease(time, t0, t1)
        params[:, :3] += fraction[:, None] * (b - a)[:3]
        params[:, 3] *= (b[3] / a[3]) ** fraction
        params[:, 4:] += fraction[:, None] * (b - a)[4:]
    rotation = camera.basis(params[:, 4], params[:, 5])
    views = np.column_stack((rotation.reshape(-1, 9), params[:, :4]))
    return views.astype("f"), states


DISPLAY = {
    "home": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 2868" width="1320" height="2868">
  <rect width="1320" height="2868" fill="#fff"/>
  <!-- Physical camera cutout. The rest of the display is full screen. -->
  <rect x="472" y="42" width="376" height="110" fill="#020307" rx="55"/>
  <circle cx="790" cy="97" r="26" fill="#0b1018"/>
  <circle cx="790" cy="97" r="16" fill="#080e14"/>
  <circle cx="798" cy="91" r="6" fill="#193152"/>
  <!-- Center the crab above its wordmark, leaving room for the tools button. -->
  <g transform="translate(480 1426)">@CRAB@</g>
  <text x="660" y="1758" text-anchor="middle" font-family="Adwaita Sans,sans-serif" font-size="137"
    font-weight="700" letter-spacing="-2" fill="#18181b">PhysiClaw<tspan
    font-weight="600" fill="#d4511a">.ai</tspan></text>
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
        # Compensate for the bright OLED under the studio AgX transform.
        # This value renders as the manual's #d4511a on the white screen.
        svg = svg.replace("#d4511a", "#6e240c")
    path = work / f"{name}.png"
    subprocess.run(["rsvg-convert", "-o", path], input=svg.encode(), check=True)
    return path


def _panel(label: str, texture: Path, w: float, h: float, r: float, gain: float) -> Any:
    """Flat emissive OLED with rounded glass corners and a packed UV texture."""
    bpy = import_module("bpy")
    tools = import_module("scene_tools")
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
    if texture.suffix == ".exr":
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


def build(scene: Any, work: Path) -> None:
    """Install the phone and key the opening application in the saved scene."""
    handset.build()
    size = handset.SCREEN_W, handset.SCREEN_H, handset.SCREEN_R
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
        "PhysiClaw · Frame rails", work / "rails.exr", PREVIEW_W, PREVIEW_H, 0, 1
    )
    home.location = np.array([handset.CX, handset.CY, handset.TOP]) * 0.001
    icon.location = np.array([handset.CX, ICON_Y, handset.TOP + 0.005]) * 0.001
    for frame, scale in ((167, 1), (170, 0.9), (172, 0.9), (175, 1)):
        icon.scale = (scale, scale, 1)
        icon.keyframe_insert("scale", frame=frame)
    rails.location = np.array([handset.CX, PREVIEW_Y, handset.TOP + 0.01]) * 0.001
    # The movie covers the wordmark and button as soon as the tip releases.
    for frame, hidden in ((1, True), (174, True), (175, False)):
        rails.hide_render = rails.hide_viewport = hidden
        rails.keyframe_insert("hide_render", frame=frame)
        rails.keyframe_insert("hide_viewport", frame=frame)
    for frame, near in ((1, 0.001), (182, 0.001), (204, 0.88)):
        scene.camera.data.clip_start = near
        scene.camera.data.keyframe_insert("clip_start", frame=frame)
    scene.frame_set(1)
