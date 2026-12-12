import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from build123d import Compound, Edge, Face, GeomType, Shape, Vector
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepTools import BRepTools_ReShape
from OCP.GeomAbs import GeomAbs_Shape
from OCP.TopoDS import TopoDS

# Shape's invariant parameter is the native OCCT type, which varies across an assembly.
type CADShape = Shape[Any]


@dataclass(frozen=True)
class Camera:
    """Camera direction (degrees) for project_to_viewport.

    Conventions:
      * Z is up in world coords.
      * azimuth: 0 = front (-Y), 90 = right (+X), -90 = left, 180 = back.
      * elevation: 0 = horizontal, 90 = top-down.
      * roll: roll around the view axis. Positive = object rotates
        clockwise on paper. 0 = world +Z projected as up.
    """

    azimuth: float
    elevation: float
    roll: float = 0.0

    def __mul__(self, distance: float) -> Vector:
        """Camera origin scaled to `distance` from world origin."""
        az = math.radians(self.azimuth)
        el = math.radians(self.elevation)
        horizontal = math.cos(el)
        return Vector(
            horizontal * math.sin(az) * distance,
            -horizontal * math.cos(az) * distance,
            math.sin(el) * distance,
        )

    __rmul__ = __mul__

    @property
    def up(self) -> Vector:
        """Up vector for project_to_viewport, rolled by ``self.roll``."""
        z = Vector(0, 0, 1)
        view_dir = (self * -1.0).normalized()
        base = (z - view_dir * view_dir.dot(z)).normalized()
        # Negative angle so positive roll rotates the object clockwise on
        # paper. Skip the rotation at 0 for float stability (Rodrigues with
        # θ=0 is mathematically identity but introduces cross-product noise).
        if self.roll == 0:
            return base
        theta = -math.radians(self.roll)
        # Rodrigues simplifies — base ⊥ view_dir means the parallel term is 0.
        return base * math.cos(theta) + view_dir.cross(base) * math.sin(theta)


FRONT = Camera(0, 0)
ISO = Camera(45, 35.2644)

# Procedure-view presets. Naming encodes azimuth / elevation / non-zero
# roll so the angle is readable at the import site. `MAIN_FRAME_VIEW` is
# the one exception — kept semantic because the angle is calibrated to
# the X-rail bbox.
FRONT_LEFT_HIGH = Camera(-30, 25)
FRONT_LEFT_LOW = Camera(-30, -20)
BACK_RIGHT_LOW_R90 = Camera(120, -20, 90)
FRONT_LEFT_LOW_R70 = Camera(-45, -20, 70)
FRONT_HIGH_L10 = Camera(15, 45, -10)
MAIN_FRAME_VIEW = Camera(-15, -15, -3)


def camera_view(
    shape: CADShape,
    camera: Camera,
    *,
    distance_factor: float = 4,
) -> tuple[Vector, Vector, Vector]:
    """Return the camera position, up vector and target for an orthographic view.

    The camera looks at the bounding box center from a distance equal to
    ``distance_factor`` times the largest absolute bounding box coordinate.
    Reuse all three vectors when projecting separate layers so they align.
    """
    bbox = shape.bounding_box()
    reach = max(abs(v) for corner in (bbox.min, bbox.max) for v in corner)
    look_at = bbox.center()
    return look_at + camera * (reach * distance_factor), camera.up, look_at


def without_belt_seams(solid: Compound) -> Compound:
    """Hide shallow belt joints in the drawing without changing the STEP model."""
    belts = [part for part in solid.descendants if part.label == "Belt"]
    if not belts:
        return solid

    replacements = BRepTools_ReShape()
    builder = BRep_Builder()
    for belt in belts:
        # Copy only the topology. Continuity belongs to the shared edges.
        drawing = Compound.cast(BRepBuilderAPI_Copy(belt.wrapped, False).Shape())
        adjacent: dict[Edge, list[Face]] = defaultdict(list)
        for face in drawing.faces():
            for edge in face.edges():
                adjacent[edge].append(face)
        for edge, faces in adjacent.items():
            if len(faces) != 2 or edge.geom_type != GeomType.LINE:
                continue
            a, b = faces
            point = edge.center()
            # The climb into the clamp bends less than 2°. Treat those joins
            # as smooth for hidden-line removal, keeping pulley bends visible.
            if a.normal_at(point).get_angle(b.normal_at(point)) < 2:
                builder.Continuity(
                    edge.wrapped, a.wrapped, b.wrapped, GeomAbs_Shape.GeomAbs_G2
                )
        replacements.Replace(belt.wrapped, drawing.wrapped)
    return Compound(TopoDS.Compound(replacements.Apply(solid.wrapped)))
