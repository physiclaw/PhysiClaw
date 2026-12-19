"""Procedural finishes for the machine, wiring, electronics and studio."""

from functools import partial
from math import tau
from typing import Any

from hardware.blender.scene import tools

RGB = tuple[float, float, float]


def _linear(hex_rgb: str, gain: float = 1) -> RGB:
    """Convert an sRGB swatch to scene-linear RGB."""

    def channel(byte: int) -> float:
        x = byte / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = bytes.fromhex(hex_rgb)
    return gain * channel(r), gain * channel(g), gain * channel(b)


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
    coat: tuple[float, float] = (0, 0.23),
    specular: float = 0.5,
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
    inputs["Coat Weight"].default_value, inputs["Coat Roughness"].default_value = coat
    inputs["Specular IOR Level"].default_value = specular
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


def _machining(tree: Any, stretch: RGB | None) -> None:
    """Spread highlights across the grain, even in wide shots."""
    if stretch:
        tangent = _node(tree, "VectorTransform", -260, -360)
        tangent.vector_type = "VECTOR"
        tangent.convert_from, tangent.convert_to = "OBJECT", "WORLD"
        # The smallest coordinate scale gives the longest tool marks.
        axis = stretch.index(min(stretch))
        tangent.inputs["Vector"].default_value = tuple(int(i == axis) for i in range(3))
    else:
        tangent = _node(tree, "Tangent", -260, -360)
        tangent.direction_type = "RADIAL"
        tangent.axis = "Z"
    inputs = tree.nodes["Principled BSDF"].inputs
    tree.links.new(tangent.outputs[0], inputs["Tangent"])
    inputs["Anisotropic"].default_value = 0.28 if stretch else 0.4
    inputs["Anisotropic Rotation"].default_value = 0.25


def _grain(
    name: str,
    color: str | RGB,
    metallic: float,
    roughness: float | tuple[float, float],
    *,
    stretch: RGB | None = None,
    rings: bool = False,
    pitch_um: float = 0,
    grain_scale: float = 4800,
    depth: float = 2,
    strength: float = 0.44,
    coat: tuple[float, float] = (0, 0.23),
    specular: float = 0.5,
) -> None:
    if isinstance(roughness, tuple):
        limits = roughness
        roughness = sum(limits) / 2
    else:
        limits = (roughness - 0.13, roughness + 0.13)
    tree = _material(name, color, metallic, roughness, coat=coat, specular=specular)
    # Object space keeps grooves fixed to moving parts. The long axis of the
    # grain follows the extrusion or the direction of the machining pass.
    coords = _node(tree, "TexCoord", -1280, 160).outputs["Object"]
    if stretch or rings:
        _machining(tree, stretch)
    vector = coords
    if stretch:
        scale = _node(tree, "VectorMath", -1030, 240)
        scale.operation = "MULTIPLY"
        tree.links.new(coords, scale.inputs[0])
        scale.inputs[1].default_value = stretch
        vector = scale.outputs[0]
    texture = height = _grain_noise(tree, vector, grain_scale)
    if pitch_um:
        grooves = _node(tree, "TexWave", -780, -230)
        if rings:
            grooves.wave_type = "RINGS"
            grooves.rings_direction = "Z"
        else:
            grooves.bands_direction = "Z"
        tree.links.new(coords, grooves.inputs["Vector"])
        # Cycles evaluates the wave at 20 radians per scaled metre.
        grooves.inputs["Scale"].default_value = tau * 1e6 / (20 * pitch_um)
        add = _node(tree, "Math", -520, -60)
        add.operation = "MULTIPLY_ADD"
        tree.links.new(grooves.outputs["Fac"], add.inputs[0])
        add.inputs[1].default_value = 1 if rings else 0.25
        tree.links.new(texture, add.inputs[2])
        height = add.outputs[0]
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
    machined = partial(_grain, grain_scale=12000)
    brushed = partial(machined, stretch=(1, 1, 0.012), depth=5)
    sawn = partial(machined, stretch=(0.045, 1, 1))
    turned = partial(machined, rings=True, pitch_um=80)
    matte = partial(_grain, depth=9)

    # Set the final studio finishes once for every chapter.
    brushed("PCB • ESP32 shield", _linear("c5c8ca", 0.39), 0.83, 0.29)
    brushed(
        "1020  |  Satin aluminium", (0.19, 0.20, 0.21), 0.9, (0.27, 0.46), strength=0.3
    )
    brushed(
        "2040  |  Black anodized aluminium",
        (0.012, 0.014, 0.0165),
        0.76,
        (0.25, 0.43),
        strength=0.32,
        coat=(0.055, 0.34),
    )
    sawn(
        "Aluminium  |  Sawn edge",
        (0.27, 0.27, 0.28),
        0.94,
        (0.29, 0.48),
        depth=12,
        strength=0.3,
    )
    _solenoid_housing()
    steel = partial(sawn, depth=4)
    steel("USB  |  Steel shield", _linear("bcbfc0", 0.4446), 0.88, (0.154, 0.444))
    steel(
        "Steel  |  Ground guide rail",
        (0.135, 0.146, 0.15),
        0.94,
        (0.24, 0.40),
        strength=0.25,
    )
    steel("Carriage  |  Body", (0.121, 0.128, 0.136), 0.95, (0.26, 0.42), strength=0.21)
    steel(
        "Steel  |  Zinc-plated nut",
        (0.178, 0.186, 0.196),
        0.94,
        (0.265, 0.46),
        strength=0.27,
    )
    steel("Steel  |  Satin", (0.17, 0.179, 0.188), 0.95, (0.235, 0.375), strength=0.2)

    turned(
        "Aluminium  |  Turned pulley",
        (0.164, 0.17, 0.18),
        0.95,
        (0.24, 0.405),
        depth=5,
        strength=0.26,
    )
    # A ground steel D-shaft catches a narrower highlight than the turned boss.
    machined(
        "Motor  |  Ground shaft",
        (0.44, 0.445, 0.45),
        1,
        (0.16, 0.26),
        stretch=(1, 1, 0.14),
        pitch_um=45,
        depth=0.4,
        strength=0.1,
    )
    turned("Motor  |  Mounting boss", (0.25, 0.255, 0.26), 0.95, 0.36, strength=0.2)
    turned("Capacitor  |  Aluminium", "bfc0bf", 0.81, 0.35)
    _grain(
        "Bearing  |  Dust shield", (0.17, 0.174, 0.18), 0.91, (0.30, 0.46), strength=0.3
    )
    turned("Bearing  |  Race", (0.305, 0.31, 0.32), 0.96, (0.16, 0.29), strength=0.16)
    turned(
        "Bearing  |  Race edge", (0.05, 0.055, 0.06), 0.86, (0.29, 0.43), strength=0.3
    )
    plated = partial(_grain, grain_scale=10000)
    plated("Brass  |  Plated", "e8b36e", 0.96, 0.26)
    plated("Steel  |  Hardened nickel", "d8d7d2", 0.94, 0.22)
    plated(
        "Carriage  |  Screws", (0.38, 0.385, 0.395), 0.92, (0.30, 0.48), strength=0.3
    )
    plated(
        "Solenoid  |  Plunger",
        (0.245, 0.228, 0.203),
        0.97,
        (0.135, 0.27),
        strength=0.09,
    )
    plated(
        "Solenoid  |  Spring", (0.29, 0.287, 0.278), 0.98, (0.115, 0.215), strength=0.06
    )
    turned(
        "Stylus  |  Polished collar",
        (0.26, 0.27, 0.28),
        0.94,
        (0.21, 0.39),
        depth=0.76,
        strength=0.18,
    )

    plastic = partial(matte, metallic=0, roughness=0.34, depth=5)
    plastic("Black ABS  |  Housing", "14151a")
    plastic("PCB • Blue spindle terminal", (0.01, 0.074, 0.35))
    plastic("PCB • Green driver socket", (0.017, 0.217, 0.083))
    plastic("PCB • Red driver spacer", (0.37, 0.009, 0.016))
    _grain("Camera  |  Gunmetal satin", "252529", 0.62, 0.42, depth=5)
    matte(
        "Carriage  |  End caps",
        (0.002, 0.04, 0.016),
        0,
        (0.33, 0.52),
        strength=0.26,
        specular=0.20,
    )
    matte("DLC32  |  Solder mask", "1a1c21", 0.21, 0.36, coat=(0.14, 0.23))
    matte("Rubber  |  Bumpers", "1b1c1d", 0, 0.64, depth=18)
    matte(
        "Steel  |  Black enamel",
        (0.012, 0.0135, 0.016),
        0.6,
        (0.30, 0.475),
        depth=25,
        strength=0.29,
        coat=(0.055, 0.34),
    )
    matte("Steel  |  Black oxide", "303033", 0.67, (0.285, 0.575), depth=6)
    matte(
        "Steel  |  Black oxide screw",
        (0.021, 0.022, 0.025),
        0.78,
        (0.21, 0.39),
        depth=6,
        strength=0.23,
    )
    matte("Stepper  |  Thermal label", "d1cbb9", 0, 0.54)

    _material("PCB • DIP switch housing", "bc2d27", 0, 0.477)
    _material("Carriage  |  Wiper seal", (0.17, 0.008, 0.006), 0, 0.58, specular=0.24)
    _material("Connector  |  Natural nylon", (0.52, 0.50, 0.45), 0, 0.51, specular=0.3)
    _material("Optics  |  Multicoated lens", "111635", 0.65, 0.093, coat=(0.5, 0.23))
    _material("PCB  |  Silkscreen", "e6e3d9", 0.03, 0.54)
    _material("Sleeve  |  PTFE", "191a20", 0, 0.4)
    _material("Steel  |  Laser mark", "625b50", 0.53, 0.44)
    _material("TMC2209  |  FR4", "116447", 0.18, 0.3, coat=(0.2, 0.23))

    matte("GT2  |  Neoprene", "151618", 0, 0.55, pitch_um=460, depth=30)
    matte(
        "Motor  |  Laminations", (0.018, 0.019, 0.021), 0.7, (0.29, 0.50), strength=0.31
    )
    _grain(
        "Solenoid  |  Black coil insulation",
        (0.005, 0.004, 0.003),
        0.04,
        0.22,
        depth=3,
        coat=(0.06, 0.23),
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
    _material("Harness • Royal blue PVC", (0.014, 0.098, 0.64), 0, 0.34)
    _material("Harness • Stranded bare copper", (0.48, 0.146, 0.041), 0.88, 0.28)
    _material("Harness • Vermilion PVC", (0.33, 0.006, 0.004), 0, 0.41, specular=0.25)

    # Black SLS/MJF PA12 has fine grain and faint layers on the side walls.
    _grain(
        "Nylon  |  Graphite PA12",
        (0.013, 0.014, 0.016),
        0,
        (0.48, 0.70),
        strength=0.41,
        specular=0.24,
        pitch_um=100,
        grain_scale=10000,
        depth=32,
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

    # Camera arm hardware has different finishes on the two seating faces.
    black = (0.006, 0.0065, 0.008)
    nickel = (0.18, 0.19, 0.205)
    matte("Flex arm  |  Coated steel", "242426", 0.49, 0.307)
    matte("Flex arm  |  Jacket", black, 0.42, (0.21, 0.35), strength=0.25)
    matte("Flex arm  |  Ferrule", black, 0.55, (0.195, 0.335), depth=6, strength=0.25)
    matte("Flex arm  |  Socket", nickel, 0.85, (0.25, 0.39), depth=6, strength=0.25)
    matte(
        "Flex arm  |  Stud seat",
        nickel,
        0.85,
        (0.25, 0.39),
        depth=25,
        strength=0.25,
        coat=(0.2, 0.23),
    )
    plated("Flex arm  |  Stud", nickel, 0.91, (0.26, 0.40), strength=0.25)
    _fabric()
