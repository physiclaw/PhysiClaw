"""Procedural finishes for the machine, wiring, electronics and studio."""

from functools import partial
from typing import Any

from hardware.blender.scene import tools

RGB = tuple[float, float, float]


def _linear(hex_rgb: str) -> RGB:
    """Convert an sRGB swatch to scene-linear RGB."""

    def channel(byte: int) -> float:
        x = byte / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = bytes.fromhex(hex_rgb)
    return channel(r), channel(g), channel(b)


def _node(tree: Any, kind: str, x: int, y: int, label: str = "") -> Any:
    node = tree.nodes.new("ShaderNode" + kind)
    node.location = x, y
    if label:
        node.label = node.name = label
    return node


def _material(
    name: str,
    color: str | RGB,
    metallic: float,
    roughness: float,
    *,
    coat: float = 0,
    transmission: float = 0,
) -> Any:
    """Accept either an sRGB hex swatch or a linear RGB triple."""
    rgb = _linear(color) if isinstance(color, str) else color
    mat = tools.material(name, rgb, metallic, roughness)
    mat.metallic, mat.roughness = metallic, roughness
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.location = 0, 300
    tree.nodes["Material Output"].location = 340, 300
    inputs = shader.inputs
    inputs["Coat Weight"].default_value = coat
    inputs["Coat Roughness"].default_value = 0.23
    inputs["Transmission Weight"].default_value = transmission
    return tree


def _relief(
    tree: Any,
    texture: Any,
    height: Any,
    limits: tuple[float, float],
    strength: float,
    depth: float,
) -> None:
    """Map surface variation to roughness and bump depth in micrometres."""
    inputs = tree.nodes["Principled BSDF"].inputs
    ramp = _node(tree, "MapRange", -260, 240)
    tree.links.new(texture, ramp.inputs["Value"])
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = limits
    tree.links.new(ramp.outputs["Result"], inputs["Roughness"])
    bump = _node(tree, "Bump", -260, -60)
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = depth * 1e-6
    tree.links.new(height, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], inputs["Normal"])


def _grain_noise(tree: Any, vector: Any, scale: float) -> Any:
    noise = _node(tree, "TexNoise", -780, 240)
    tree.links.new(vector, noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Roughness"].default_value = 0.62
    return noise.outputs["Fac"]


def _grain(
    name: str,
    color: str | RGB,
    metallic: float,
    roughness: float,
    *,
    stretch: RGB | None = None,
    rings: bool = False,
    wave: float = 0,
    depth: float = 2,
    strength: float = 0.44,
    limits: tuple[float, float] | None = None,
    coat: float = 0,
) -> None:
    tree = _material(name, color, metallic, roughness, coat=coat)
    # Object space keeps grooves fixed to moving parts. The long axis of the
    # grain follows the extrusion or the direction of the machining pass.
    coords = _node(tree, "TexCoord", -1280, 160).outputs["Object"]
    vector = coords
    if stretch:
        scale = _node(tree, "VectorMath", -1030, 240)
        scale.operation = "MULTIPLY"
        tree.links.new(coords, scale.inputs[0])
        scale.inputs[1].default_value = stretch
        vector = scale.outputs[0]
    texture = height = _grain_noise(tree, vector, 12000 if stretch else 4800)
    if wave:
        grooves = _node(tree, "TexWave", -780, -230)
        if rings:
            grooves.wave_type = "RINGS"
            grooves.rings_direction = "Z"
        else:
            grooves.bands_direction = "Z"
        tree.links.new(coords, grooves.inputs["Vector"])
        grooves.inputs["Scale"].default_value = wave
        grooves.inputs["Distortion"].default_value = 0.3
        grooves.inputs["Detail"].default_value = 1
        add = _node(tree, "Math", -520, -60)
        tree.links.new(texture, add.inputs[0])
        tree.links.new(grooves.outputs["Fac"], add.inputs[1])
        height = add.outputs[0]
    limits = limits or (roughness - 0.13, roughness + 0.13)
    _relief(tree, texture, height, limits, strength, depth)


def _solenoid_housing() -> None:
    """Fine zinc grain and a soft studio reflection across the flat stamping."""
    tree = _material("Solenoid  |  Zinc plated steel", "b6b0a5", 0.97, 0.22)
    link = tree.links.new
    coords = _node(tree, "TexCoord", -1340, 180).outputs
    grain = _grain_noise(tree, coords["Object"], 2900)
    _relief(tree, grain, grain, (0.1, 0.34), 0.5, 17)

    # Project a broad reflection band along the case. Its position follows
    # the viewing angle, while the fine grain stays on the moving metal.
    ray = _node(tree, "VectorMath", -1040, 660)
    ray.operation = "MULTIPLY_ADD"
    link(coords["Reflection"], ray.inputs[0])
    ray.inputs[1].default_value = (0.38, 0.38, 0.38)
    link(coords["Generated"], ray.inputs[2])
    band = _node(tree, "VectorMath", -780, 660)
    band.operation = "DOT_PRODUCT"
    link(ray.outputs[0], band.inputs[0])
    band.inputs[1].default_value = (0, -0.16, 1)
    reflection = _node(tree, "ValToRGB", -460, 660, "Satin zinc")
    link(band.outputs["Value"], reflection.inputs["Fac"])
    ramp = reflection.color_ramp
    ramp.interpolation = "B_SPLINE"
    ramp.elements[0].color = (0.42, 0.4, 0.35, 1)
    ramp.elements.new(0.27).color = (0.1, 0.094, 0.08, 1)
    ramp.elements.new(0.47).color = (0.048, 0.045, 0.04, 1)
    ramp.elements.new(0.7).color = (0.46, 0.445, 0.415, 1)
    ramp.elements[-1].color = (0.23, 0.215, 0.195, 1)
    link(
        reflection.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"]
    )


def _fabric() -> None:
    """Weave the silver cap directly on the conductive stylus' UV unwrap."""
    silver = (0.14, 0.14, 0.14)
    tree = _material("Stylus  |  Conductive fabric", silver, 0.37, 0.41)
    link = tree.links.new
    uv = _node(tree, "UVMap", -3540, 250, "Draped textile")
    uv.uv_map = "Stitch layout"
    noise = _node(tree, "TexNoise", -3310, 220, "Thread variation")
    link(uv.outputs["UV"], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = 75
    noise.inputs["Roughness"].default_value = 0.65
    offset = _node(tree, "VectorMath", -3080, 220, "Slight yarn irregularity")
    offset.operation = "SCALE"
    link(noise.outputs["Color"], offset.inputs[0])
    offset.inputs["Scale"].default_value = 0.0043
    coords = _node(tree, "VectorMath", -2870, 320, "Cloth coordinates")
    link(uv.outputs["UV"], coords.inputs[0])
    link(offset.outputs[0], coords.inputs[1])
    axes = _node(tree, "SeparateXYZ", -2670, 320, "Warp and weft")
    link(coords.outputs[0], axes.inputs[0])

    def math_node(name: str, x: int, y: int, op: str, a: Any, b: Any = None) -> Any:
        node = _node(tree, "Math", x, y, name)
        node.operation = op
        link(a, node.inputs[0])
        if isinstance(b, (int, float)):
            node.inputs[1].default_value = b
        elif b is not None:
            link(b, node.inputs[1])
        return node.outputs[0]

    # Bend each pair of ribs in opposite directions. Offset their height
    # along the row so adjacent loops look interlocked.
    u = math_node("Stitch columns", -2470, 460, "MULTIPLY", axes.outputs["X"], 225.5502)
    v = math_node("Stitch rows", -2470, 180, "MULTIPLY", axes.outputs["Y"], 379.1577)
    legs = math_node("Left and right legs", -2270, 360, "SINE", u)
    loops = math_node("Loop height", -2270, 140, "SINE", v)
    over = math_node("Over and under", -2270, -80, "COSINE", v)
    wave = math_node("Alternating loops", -2070, 360, "MULTIPLY", legs, loops)
    width = math_node("Loop width", -1870, 360, "MULTIPLY", wave, 0.69)
    bend = math_node("Loop bend", -1670, 460, "ADD", u, width)
    pair = math_node("Paired yarns", -1470, 460, "MULTIPLY", bend, 2)
    ribs = math_node("Stitched ribs", -1270, 460, "COSINE", pair)
    overlap = math_node("Loop overlap", -1270, 220, "MULTIPLY", over, 0.32)
    profile = math_node("Thread profile", -1070, 460, "SUBTRACT", overlap, ribs)
    height = math_node("Height range", -870, 460, "MULTIPLY", profile, 0.435)
    crown = math_node("Yarn crown", -670, 460, "ADD", height, 0.535)

    fine = _node(tree, "TexNoise", -940, -80, "Fine filaments")
    link(uv.outputs["UV"], fine.inputs["Vector"])
    fine.inputs["Scale"].default_value = 682
    fine.inputs["Detail"].default_value = 1.7
    fine.inputs["Roughness"].default_value = 0.62
    grain = math_node("Surface grain", -690, -80, "MULTIPLY", fine.outputs["Fac"], 0.42)
    relief = math_node("Thread and filament relief", -490, -80, "ADD", crown, grain)
    _relief(tree, fine.outputs["Fac"], relief, (0.32, 0.50), 0.78, 40)

    color = _node(tree, "ValToRGB", -320, 560, "Silver thread")
    link(crown, color.inputs["Fac"])
    ramp = color.color_ramp
    ramp.interpolation = "EASE"
    dark, bright = ramp.elements
    dark.position, dark.color = 0.085, (0.018, 0.018, 0.018, 1)
    bright.position, bright.color = 0.955, (0.38, 0.38, 0.38, 1)
    ramp.elements.new(0.5).color = (*silver, 1)
    inputs = tree.nodes["Principled BSDF"].inputs
    link(color.outputs["Color"], inputs["Base Color"])
    inputs["Sheen Weight"].default_value = 0.24
    inputs["Sheen Tint"].default_value = (0.9, 0.9, 0.9, 1)

    # Keep the node names so the fabric and collar share the same fade.
    for node, label in [
        ("Map Range", "Soft highlights"),
        ("Bump", "Thread relief"),
        ("Principled BSDF", "Conductive textile"),
        ("Material Output", "Fabric surface"),
    ]:
        tree.nodes[node].label = label


def build() -> None:
    """Populate the materials by name before assigning them to CAD meshes."""
    brushed = partial(_grain, stretch=(1, 1, 0.048))
    sawn = partial(_grain, stretch=(0.045, 1, 1))
    turned = partial(sawn, rings=True, wave=3900)
    matte = partial(_grain, depth=9)
    layered = partial(_grain, wave=680, depth=45)

    brushed("1020  |  Satin aluminium", "c5c8ca", 0.83, 0.29)
    brushed("2040  |  Black anodized aluminium", "26272b", 0.76, 0.293, coat=0.15)

    sawn("Aluminium  |  Sawn edge", "b3afac", 0.9, 0.312)
    _solenoid_housing()
    sawn(
        "Steel  |  Ground guide rail",
        "bcbfc0",
        0.88,
        0.299,
        depth=4,
        limits=(0.154, 0.444),
    )

    turned(
        "Aluminium  |  Turned faces", "d4d6d7", 0.9, 0.265, depth=5, limits=(0.12, 0.41)
    )
    turned("Brass  |  Plated", "e8b36e", 0.92, 0.202)
    turned("Capacitor  |  Aluminium", "bfc0bf", 0.81, 0.35)
    turned("Idler  |  Drawn seal", "a9a9a6", 0.91, 0.264)
    turned("Idler  |  Inner race", "8a8b8c", 0.88, 0.31)
    turned("Idler  |  Race edge", "636264", 0.85, 0.347)
    turned("Steel  |  Hardened nickel", "d8d7d2", 0.94, 0.189, limits=(0.06, 0.319))
    turned(
        "Stylus  |  Polished collar",
        (0.68, 0.67, 0.645),
        0.985,
        0.101,
        depth=0.76,
        strength=0.24,
        limits=(0.065, 0.133),
    )

    matte("Black ABS  |  Housing", "14151a", 0.07, 0.326)
    _grain("Camera  |  Gunmetal satin", "252529", 0.62, 0.42, depth=5)
    matte("Carriage  |  End caps", "047561", 0.05, 0.36)
    matte("DLC32  |  Solder mask", "1a1c21", 0.21, 0.36, coat=0.14)
    matte("Flex arm  |  Coated steel", "242426", 0.49, 0.307)
    matte("Rubber  |  Bumpers", "1b1c1d", 0, 0.551)
    matte(
        "Steel  |  Black enamel",
        "1e2023",
        0.47,
        0.41,
        coat=0.2,
        depth=25,
        limits=(0.265, 0.555),
    )
    matte(
        "Steel  |  Black oxide", "303033", 0.67, 0.43, depth=17, limits=(0.285, 0.575)
    )
    matte("Stepper  |  Thermal label", "d1cbb9", 0, 0.54)

    _material("Carriage  |  Wiper seal", "bc2d27", 0.05, 0.477)
    _material("Connector  |  Natural nylon", "ece9dc", 0, 0.45)
    _material("Optics  |  Multicoated lens", "111635", 0.65, 0.093, coat=0.5)
    _material("PCB  |  Silkscreen", "e6e3d9", 0.03, 0.54)
    _material("Sleeve  |  PTFE", "191a20", 0.03, 0.4)
    _material("Steel  |  Laser mark", "625b50", 0.53, 0.44)
    _material("TMC2209  |  FR4", "116447", 0.18, 0.3, coat=0.2)
    _material("Webcam  |  Aperture", "03050a", 0.1, 0.41)
    _material("Webcam  |  IR filter", "123054", 0.71, 0.144, coat=0.47)
    _material("Webcam  |  Mold seam", "101115", 0.15, 0.5)
    _material("Wire  |  Blue", "18549e", 0, 0.34)
    _material("Wire  |  Red", "bd1423", 0, 0.34)

    layered("GT2  |  Neoprene", "151618", 0.04, 0.52)
    layered("Motor  |  Laminations", "2a292b", 0.6, 0.5, limits=(0.27, 0.53))
    _grain(
        "Solenoid  |  Black coil insulation",
        (0.005, 0.004, 0.003),
        0.04,
        0.22,
        depth=3,
        coat=0.06,
    )

    _material("Harness • Charcoal PVC", (0.008, 0.009, 0.012), 0, 0.31)
    _material("Harness • Cherry PVC", (0.55, 0.012, 0.009), 0, 0.31)
    _material("Harness • Cobalt PVC", (0.008, 0.048, 0.52), 0, 0.31)
    _material("Harness • Forest green PVC", (0.004, 0.208, 0.082), 0, 0.31)
    _material("Harness • Graphite spiral sheath", (0.012, 0.014, 0.019), 0, 0.36)
    # The animated joints and tube tie are added after the part library is saved.
    tools.material(
        "Harness • Heat shrink", (0.016, 0.019, 0.023), 0, 0.48
    ).use_fake_user = True
    _material("Harness • Natural nylon", (0.78, 0.76, 0.68), 0, 0.4)
    _material("Harness • Royal blue PVC", (0.014, 0.098, 0.64), 0, 0.34)
    _material("Harness • Stranded bare copper", (0.89, 0.36, 0.15), 0.88, 0.28)
    _material("Harness • Vermilion PVC", (0.67, 0.018, 0.012), 0, 0.34)

    _grain(
        "Nylon  |  Graphite FDM",
        "28292b",
        0.065,
        0.5,
        wave=1720,
        depth=64,
        limits=(0.355, 0.645),
    )

    _material("PCB • Ceramic", (0.46, 0.3, 0.155), 0.12, 0.4)
    _material("PCB • Cobalt anodized aluminum", (0.01, 0.035, 0.46), 0.7, 0.26)
    _material("PCB • Graphite ink", (0.017, 0.019, 0.022), 0, 0.4)
    _material("PCB • Immersion gold", (0.92, 0.49, 0.11), 0.9, 0.25)
    _material("PCB • Mini fuse", (0.7, 0.004, 0.008), 0.04, 0.17, transmission=0.65)
    _material("PCB • Mold compound", (0.022, 0.025, 0.026), 0.11, 0.52)
    _material("PCB • RF shield printing", (0.116, 0.135, 0.15), 0.65, 0.48)
    _material("PCB • Signal traces under mask", (0.028, 0.035, 0.036), 0.36, 0.25)
    _material("PCB • Socket PBT", (0.009, 0.011, 0.015), 0.03, 0.34)
    _material("PCB • Tin plating", (0.5, 0.53, 0.56), 0.82, 0.3)
    _material("PCB • Warm white epoxy", (0.8, 0.815, 0.76), 0, 0.4)

    _fabric()
