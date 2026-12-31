"""Build PCB assembly models in the supplier STEP coordinate frames (mm)."""

import sys
from pathlib import Path
from typing import Any

from build123d import (
    Axis,
    Color,
    Compound,
    Cylinder,
    Face,
    FontStyle,
    GeomType,
    Keep,
    Plane,
    Polygon,
    Pos,
    Rot,
    Shape,
    Shell,
    Solid,
    Sphere,
    Text,
    available_fonts,
    export_step,
    extrude,
    fillet,
    import_step,
    revolve,
)
from OCP.collections import Sequence_TDF_Label
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool


# Different CAD primitives wrap different native OCCT types.
def finish[ShapeT: Shape[Any]](
    shape: ShapeT, label: str, rgb: tuple[float, float, float]
) -> ShapeT:
    shape.label = label
    shape.color = Color(*rgb)
    return shape


def shield_font() -> str:
    regular = {f.name for f in available_fonts() if FontStyle.REGULAR in f.styles}
    for name in ("Arial", "Liberation Sans", "DejaVu Sans"):
        if name in regular:
            return name
    raise RuntimeError(
        "Install Arial, Liberation Sans or DejaVu Sans for the ESP32 marking"
    )


def esp32_appearance(module: Compound, *, family: str) -> Compound:
    # The two Espressif STEP models use different Z datums and coax locations.
    if family == "ESP32-S3-WROOM-1U":
        shield_z = 3.2
        coax = Pos(15.00632, 16.743426, -0.0349)
    else:
        shield_z = 3.2349
        coax = Pos(14.732, 16.129)
    (top,) = (
        f
        for f in module.faces()
        if 235 < f.area < 237 and abs(f.center().Z - shield_z) < 1e-4
    )
    shield = extrude(top, dir=(0, 0, 1), amount=0.003)
    pieces = [finish(shield, "Shield finish", (0.58, 0.61, 0.63))]
    ink_z = shield.bounding_box().max.Z
    font = shield_font()
    for label, size, x, y in (
        ("ESPRESSIF", 1.75, 8.2, 12.0),
        (family, 1.29, 8.65, 8.85),
    ):
        ink = Pos(x, y, ink_z) * extrude(Text(label, size, font=font), amount=0.004)
        pieces.append(finish(ink, label, (0.18, 0.19, 0.20)))

    # Plating on the antenna connector follows its tapered rim and domed contact.
    profile = Plane.XZ * Polygon(
        (0.849, 1.985),
        (0.849, 2.0849),
        (0.93, 2.0849),
        (1, 1.9849),
        (1, 1.56),
        (1.005, 1.56),
        (1.005, 1.988),
        (0.933, 2.091),
        (0.843, 2.091),
        (0.843, 1.985),
        align=None,
    )
    rim = coax * revolve(profile, axis=Axis.Z)
    dome = Sphere(0.256, arc_size1=0, align=None) - Sphere(0.25)  # type: ignore[arg-type]  # build123d accepts an unaligned hemisphere.
    gold = (0.80, 0.61, 0.24)
    pieces.append(finish(rim, "Plated coax shell", gold))
    pieces.append(finish(coax * Pos(0, 0, 1.8349) * dome, "Plated coax contact", gold))
    return Compound(children=pieces, label=f"{family} surface detail")


def jack_metalwork(jack: Compound) -> Compound:
    front, body = sorted(jack.solids(), key=lambda solid: solid.volume)
    rear_cap = Plane((4.6, 0, 0), z_dir=(1, 0, 0))
    faces: list[Face] = []
    for face in body.faces():
        bounds = face.bounding_box()
        flat = face.geom_type == GeomType.PLANE and face.area > 100
        side = flat and abs(abs(bounds.center().Y) - 5.25) < 1e-4
        roof = flat and abs(bounds.center().Z - 5) < 1e-4
        bend = (
            face.geom_type == GeomType.CYLINDER
            and face.area > 9
            and bounds.max.Z > 4.99
            and (bounds.min.Y > 4.5 or bounds.max.Y < -4.5)
        )
        if not (side or roof or bend):
            continue
        if side:
            # Cover the molded lettering while preserving the retaining window.
            (window,) = (
                w
                for w in face.inner_wires()
                if w.bounding_box().min.X > 2.8 and w.bounding_box().max.Z < 0
            )
            panel = Face(face.outer_wire(), [window])
            face = panel if panel.normal_at().dot(face.normal_at()) > 0 else -panel
        cut = face.split(rear_cap, keep=Keep.BOTTOM)
        assert isinstance(cut, Face)
        faces.extend(cut.faces())
    jacket = Solid.thicken(Shell(faces), 0.018)
    (rim,) = (
        f
        for f in front.faces()
        if f.geom_type == GeomType.PLANE
        and abs(f.center().X + 6.6) < 1e-5
        and f.area > 55
    )
    bezel = Solid.thicken(rim, 0.009)

    # Bring the catalog contact to the selected 2.50 mm diameter.
    pin = Pos(-2.85, 0, 0) * Rot(0, 90, 0) * Cylinder(1.25, 4.5)
    nose = pin.edges().sort_by(Axis.X)[0]
    contact = fillet(nose, 0.6).cut(jack)
    nickel = (0.67, 0.69, 0.72)
    return Compound(
        children=[
            finish(jacket, "Folded nickel-plated shell", nickel),
            finish(bezel, "Nickel-plated front bezel", nickel),
            finish(contact, "2.50 mm center contact", (0.78, 0.60, 0.28)),
        ],
        label="HRO DC-053D-25A metalwork",
    )


def remove_catalog_marking(source: Path, target: Path, surface: Plane) -> None:
    """Remove the raised print flush with its face, retaining the STEP face colors."""
    doc = TDocStd_Document(TCollection_ExtendedString("XCAF"))
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(source)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise RuntimeError(f"Could not read {source.name}")

    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = Sequence_TDF_Label()
    shapes.GetFreeShapes(roots)
    if roots.Length() != 1:
        raise ValueError(f"Expected one connector in {source.name}")
    root = roots.Value(1)
    kept = []
    for solid in Shape.cast(shapes.GetShape_s(root)).solids():
        bounds = surface.to_local_coords(solid.bounding_box())
        if bounds.min.Z >= -1e-6:
            continue  # The USB-C lettering is separate from the metal shell.
        if bounds.max.Z > 1e-6:
            # The solenoid terminal has lettering molded into its blue housing.
            label = TDF_Label()
            if not shapes.FindSubShape(root, solid.wrapped, label):
                raise ValueError(f"Missing housing label in {source.name}")
            bottom = solid.split(surface, keep=Keep.BOTTOM)
            assert isinstance(bottom, Solid)
            solid = bottom.clean()
            shapes.SetShape(label, solid.wrapped)
        kept.append(solid)
    shapes.SetShape(root, Compound(kept).wrapped)

    writer = STEPCAFControl_Writer()
    if (
        not writer.Transfer(doc, STEPControl_AsIs)
        or writer.Write(str(target)) != IFSelect_RetDone
    ):
        raise RuntimeError(f"Could not export {target.name}")


def generate(models: Path, output: Path) -> None:
    for family in ("ESP32-WROOM-32UE", "ESP32-S3-WROOM-1U"):
        model = models / f"{family}.step"
        if model.is_file():
            target = output / f"{family}-appearance.step"
            if not export_step(
                esp32_appearance(import_step(model), family=family), target
            ):
                raise RuntimeError(f"Could not export {target.name}")

    target = output / "HRO-DC-053D-25A-metalwork.step"
    if not export_step(
        jack_metalwork(import_step(models / "HRO-DC-053D-25A.step")), target
    ):
        raise RuntimeError(f"Could not export {target.name}")

    for name, surface in (
        ("HRO-TYPE-C-31-M-12", Plane.XY.offset(3.25)),
        ("KEFA-KF301-5.0-2P", Plane((0, 3.85, 0), z_dir=(0, 1, 0))),
    ):
        remove_catalog_marking(
            models / f"{name}.step", output / f"{name}-unmarked.step", surface
        )


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
