"""Principled finishes for the high-key assembly shots, in scene-linear RGB."""

from collections.abc import Iterable
from typing import Any


def _motor(mesh: Any) -> None:
    # The two motors share a mesh. Their nickel also appears on contacts,
    # springs and bearings, so isolate the two motor finishes on that mesh.
    boss = mesh.materials[1].copy()
    shaft = boss.copy()
    boss.name, shaft.name = "Motor mounting boss", "Ground motor shaft"
    mesh.materials[1] = boss
    index = len(mesh.materials)
    mesh.materials.append(shaft)
    # The mounting boss ends at local Z = 9.5 mm. The shaft faces have
    # centres above 10 mm, including the flat on the D-shaped end.
    for face in mesh.polygons:
        if face.material_index == 1 and face.center.z > 0.010:
            face.material_index = index


def apply(objects: Iterable[Any], materials: Any) -> None:
    """Keep the source machining grain and the animation's opacity links."""
    # Use the same metal response even when a chapter omits some parts.
    for name, gain in (
        ("Steel  |  Ground guide rail", 0.4446),
        ("Aluminium  |  Turned faces", 0.42),
        ("1020  |  Satin aluminium", 0.39),
        ("Solenoid  |  Zinc plated steel", 0.39),
    ):
        material = materials.get(name)
        if material:
            base = material.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
            base.default_value = (*[x * gain for x in base.default_value[:3]], 1)
            material.diffuse_color = base.default_value

    # Several stock materials double as finishes for solder, switches or
    # camera trim. Share each copy only among matching assembly parts.
    copies: dict[str, Any] = {}

    def separate(obj: Any, index: int, name: str) -> None:
        slot = obj.material_slots[index]
        if name not in copies:
            copies[name] = slot.material.copy()
            copies[name].name = name
        slot.link = "OBJECT"
        slot.material = copies[name]

    motors = set()
    for obj in objects:
        if obj.name.startswith("NEMA 17"):
            motors.add(obj.data)
        elif obj.name.startswith("Extrusion1020"):
            separate(obj, 0, "Satin crossbeam")
        elif obj.name.startswith("TNut"):
            separate(obj, 0, "Zinc T-nut")
        elif obj.name.startswith("Screw "):
            separate(obj, 0, "Oxide screw")
        elif obj.name.startswith(("GT2 idler", "Motor pulley")):
            separate(obj, 0, "Turned pulley")
        elif obj.name.startswith("Shoulder screw"):
            separate(obj, 0, "Satin shoulder")
        elif obj.name == "Solenoid body":
            separate(obj, 1, "Solenoid plunger")
        elif obj.name == "Return spring":
            separate(obj, 0, "Solenoid spring")
        elif obj.name.startswith("MGN9H rail"):
            separate(obj, 0, "Ground rail")
        elif obj.name.startswith("MGN9H carriage"):
            separate(obj, 0, "Carriage body")
            separate(obj, 2, "Carriage wiper")
            separate(obj, 3, "Carriage screws")
    for mesh in motors:
        _motor(mesh)

    def finish(
        name: str,
        rgb: tuple[float, float, float],
        metallic: float,
        roughness: tuple[float, float] | float,
        bump: float = 0.3,
        *,
        coat: float | None = None,
        specular: float | None = None,
    ) -> None:
        mat = materials.get(name)
        if not mat:
            return
        nodes = mat.node_tree.nodes
        inputs = nodes["Principled BSDF"].inputs
        mat.diffuse_color = (*rgb, 1)
        inputs["Base Color"].default_value = (*rgb, 1)
        inputs["Metallic"].default_value = metallic
        if isinstance(roughness, tuple):
            # Textured parts use Noise → Map Range → Roughness.
            ramp = nodes["Map Range"].inputs
            ramp["To Min"].default_value, ramp["To Max"].default_value = roughness
            nodes["Bump"].inputs["Strength"].default_value = bump
        else:
            inputs["Roughness"].default_value = roughness
        if coat is not None:
            inputs["Coat Weight"].default_value = coat
            inputs["Coat Roughness"].default_value = 0.34
        if specular is not None:
            inputs["Specular IOR Level"].default_value = specular

    # Dark anodizing, exposed cut ends and silver crossbeams.
    finish(
        "2040  |  Black anodized aluminium",
        (0.012, 0.014, 0.0165),
        0.76,
        (0.25, 0.43),
        0.32,
        coat=0.055,
    )
    finish("Aluminium  |  Sawn edge", (0.27, 0.27, 0.28), 0.94, (0.29, 0.48))
    finish("Satin crossbeam", (0.19, 0.20, 0.21), 0.9, (0.27, 0.46))
    finish("Zinc T-nut", (0.178, 0.186, 0.196), 0.94, (0.265, 0.46), 0.27)
    finish("Oxide screw", (0.021, 0.022, 0.025), 0.73, (0.265, 0.49), 0.37)

    # Darker satin steel keeps the shaft distinct from the mounting boss.
    finish("Motor mounting boss", (0.165, 0.176, 0.185), 0.93, (0.335, 0.495), 0.24)
    finish("Ground motor shaft", (0.128, 0.141, 0.156), 0.96, (0.315, 0.46), 0.22)
    finish("Motor  |  Laminations", (0.018, 0.019, 0.021), 0.7, (0.29, 0.50), 0.31)
    finish("Connector  |  Natural nylon", (0.52, 0.50, 0.45), 0, 0.51, specular=0.3)
    finish(
        "Steel  |  Black enamel",
        (0.012, 0.0135, 0.016),
        0.6,
        (0.30, 0.475),
        0.29,
        coat=0.055,
    )
    finish(
        "Nylon  |  Graphite FDM",
        (0.013, 0.014, 0.016),
        0,
        (0.39, 0.61),
        0.41,
        specular=0.24,
    )
    finish("Turned pulley", (0.164, 0.17, 0.18), 0.95, (0.27, 0.45), 0.20)
    finish("Satin shoulder", (0.17, 0.179, 0.188), 0.95, (0.285, 0.415), 0.20)
    finish("Idler  |  Drawn seal", (0.345, 0.35, 0.347), 0.91, (0.275, 0.435))

    # Preserve the thread crests and the collar profile against the white sweep.
    finish("Solenoid plunger", (0.19, 0.20, 0.21), 0.94, (0.26, 0.42), 0.22)
    finish("Solenoid spring", (0.21, 0.22, 0.23), 0.92, (0.28, 0.46), 0.20)
    finish("Stylus  |  Polished collar", (0.26, 0.27, 0.28), 0.94, (0.21, 0.39), 0.18)
    finish("Harness • Vermilion PVC", (0.33, 0.006, 0.004), 0, 0.41, specular=0.25)

    # Keep the green moulded end caps and red wipers non-metallic.
    finish("Ground rail", (0.135, 0.146, 0.15), 0.94, (0.24, 0.40), 0.25)
    finish("Carriage body", (0.121, 0.128, 0.136), 0.95, (0.26, 0.42), 0.21)
    finish("Carriage screws", (0.38, 0.385, 0.395), 0.92, (0.30, 0.48))
    finish(
        "Carriage  |  End caps",
        (0.002, 0.04, 0.016),
        0,
        (0.33, 0.52),
        0.26,
        specular=0.20,
    )
    finish("Carriage wiper", (0.17, 0.008, 0.006), 0, 0.50, specular=0.24)
