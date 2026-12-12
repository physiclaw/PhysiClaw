"""Reusable GT2 belt geometry; callers supply fully positioned waypoints."""

import math
from collections.abc import Iterable, Sequence
from itertools import pairwise

from build123d import MM, Solid, Vector, Wire

from hardware.parts._fits import positive_mm
from hardware.parts.base import BaseStandardPart, BomKey, GeometryKey, ModelShape
from hardware.parts.standard.pulley import belt_width as pulley_belt_width
from hardware.parts.standard.pulley import pitch_diameter as pulley_pitch_diameter

# ── GT2 belt parameters ───────────────────────────────────────────────────────
belt_width = pulley_belt_width  # along pulley / idler axes
belt_thickness = 1.38 * MM  # GT2 total thickness (backing + tooth)
idler_pitch_r = pulley_pitch_diameter / 2  # ≈ 6.37 mm
wrap_r = idler_pitch_r + belt_thickness / 2  # belt centerline radius at wrap


type _Point3D = tuple[float, float, float]


def _point3d(point: Sequence[float]) -> _Point3D:
    """Use Z = 0 for two-coordinate waypoints, as build123d does."""
    if len(point) not in (2, 3) or any(
        isinstance(value, bool) or not math.isfinite(value) for value in point
    ):
        raise ValueError("Belt points need two or three finite coordinates")
    return point[0], point[1], point[2] if len(point) == 3 else 0.0


def _tangent_angle(start: _Point3D, end: _Point3D, radius_delta: float) -> float:
    """Return the forward tangent angle in radians from +X toward +Z."""
    dx, dz = end[0] - start[0], end[2] - start[2]
    span = math.hypot(dx, dz)
    if span < 1e-9:
        raise ValueError("Belt wraps need distinct neighboring points in XZ")
    if span <= abs(radius_delta):
        raise ValueError("Belt wrap radii leave no straight tangent between points")
    # The offset magnitude is the difference in radii for an external
    # tangent and their sum for an internal tangent.
    return math.atan2(dz, dx) + math.asin(radius_delta / span)


def _wrap_points(
    center: _Point3D,
    signed_radius: float,
    entry_angle: float,
    exit_angle: float,
    step_deg: float,
) -> list[_Point3D]:
    """Intersect consecutive tangents so the polygon stays outside the pulley."""
    sweep = math.remainder(exit_angle - entry_angle, math.tau)
    if abs(sweep) <= 1e-6:
        # Almost coincident tangents must not round into a complete turn.
        sweep = 0.0
    elif sweep * signed_radius < 0:
        # Follow the chosen wrap direction even when the arc exceeds 180°.
        sweep += math.copysign(math.tau, signed_radius)
    count = max(2, math.ceil(math.degrees(abs(sweep)) / step_deg)) if sweep else 1
    step = sweep / count
    # Each vertex lies on the angle bisector. Its distance projected onto
    # either tangent's normal must equal the wrap radius.
    radius = signed_radius / math.cos(step / 2)
    x, y, z = center
    points = []
    for k in range(count):
        angle = entry_angle + (k + 0.5) * step
        points.append((x + radius * math.sin(angle), y, z - radius * math.cos(angle)))
    return points


def _level_run(start: _Point3D, end: _Point3D, fraction: float) -> _Point3D:
    """Interpolate in XZ while holding the starting point's Y coordinate."""
    x, y, z = start
    return x + fraction * (end[0] - x), y, z + fraction * (end[2] - z)


def _expand_wraps(
    waypoints: Sequence[tuple[Sequence[float], float | None]], step_deg: float = 10
) -> list[_Point3D]:
    """Join pulley wraps with straight tangents in the XZ plane.

    The belt passes through the endpoints and any waypoint with radius None.
    At each pulley, the turn through the three neighboring waypoints sets
    the wrap direction. Changes in Y occur only on straight runs.
    """
    if isinstance(step_deg, bool) or not math.isfinite(step_deg) or step_deg <= 0:
        raise ValueError("step_deg must be finite and positive")
    points = [_point3d(point) for point, _ in waypoints]
    # Signed radii encode the side of the tangent on which each center lies.
    # Explicit points (including the endpoints) have zero radius.
    radii = [0.0] * len(points)
    for i in range(1, len(points) - 1):
        radius = waypoints[i][1]
        if radius is None:
            continue
        positive_mm("Belt wrap radius", radius)
        (ax, _, az), (x, _, z), (bx, _, bz) = points[i - 1 : i + 2]
        cross = (x - ax) * (bz - z) - (z - az) * (bx - x)
        radii[i] = radius if cross >= 0 else -radius

    out: list[_Point3D] = []
    for i, center in enumerate(points):
        r = radii[i]
        if r:
            entry_angle = _tangent_angle(points[i - 1], center, radii[i - 1] - r)
            exit_angle = _tangent_angle(center, points[i + 1], r - radii[i + 1])
            section = _wrap_points(center, r, entry_angle, exit_angle, step_deg)
        else:
            section = [center]
        if out and out[-1][1] != center[1]:
            # Reserve half the connecting run for one pulley, or one third
            # at each end when joining two pulleys on different planes.
            start, end = out[-1], section[0]
            fraction = 1 / 3 if radii[i - 1] and r else 1 / 2
            if radii[i - 1]:
                out.append(_level_run(start, end, fraction))
            if r:
                out.append(_level_run(end, start, fraction))
        out.extend(section)
    return out


def _perp_y(z_dir: Sequence[float]) -> tuple[float, float, float]:
    """Project world +Y onto the belt's cross section to orient its width.

    Use +X when the belt runs parallel to Y.
    """
    zx, zy, zz = z_dir
    px, py, pz = -zy * zx, 1 - zy * zy, -zy * zz
    length = math.sqrt(px * px + py * py + pz * pz)
    if length < 1e-6:
        return (1, 0, 0)
    return (px / length, py / length, pz / length)


class Belt(BaseStandardPart):
    """GT2 belt with shared miter sections along a polyline centerline.

    Adjacent segments use the same section at each bend, so their surfaces
    meet without the notches and exposed end caps of independent extrusions.
    Width tracks world Y (the pulley / idler axis direction).

    Route selection and motor placement belong to hardware.assembly.belt_routing.
    """

    def __init__(
        self,
        path: Iterable[tuple[Iterable[float], float | None]],
        name: str = "",
        qty: int = 1,
    ) -> None:
        super().__init__(qty=qty)
        self.path = tuple((tuple(point), radius) for point, radius in path)
        # Validate before cache lookup because True and 1 compare equal in keys.
        self._centerline = tuple(_expand_wraps(self.path))
        self.name = name

    def name_suffix(self) -> str:
        return f"_{self.name}_x{self.qty}" if self.name else f"_x{self.qty}"

    def bom_key(self) -> BomKey:
        # Both routes share a BOM line because they use the same belt stock.
        return ("Belt", "GT2", "loop")

    def geom_key(self) -> GeometryKey:
        return ("Belt", self._centerline)

    def _build(self) -> ModelShape:
        points: list[Vector] = []
        for point in map(Vector, self._centerline):
            if not points or (point - points[-1]).length > 1e-6:
                points.append(point)
        if len(points) < 2:
            raise ValueError("Belt path must contain a nonzero-length segment")
        directions = [(b - a).normalized() for a, b in pairwise(points)]
        sections = []
        for i, point in enumerate(points):
            incoming = directions[max(0, i - 1)]
            outgoing = directions[min(i, len(directions) - 1)]
            bisector = incoming + outgoing
            if bisector.length < 1e-6:
                raise ValueError("Belt path reversals need a rounded bend")
            normal = bisector.normalized()
            projection = normal.dot(incoming)
            width = Vector(_perp_y(tuple(incoming))) * (belt_width / 2)
            thickness = incoming.cross(width.normalized()) * (belt_thickness / 2)
            corners = []
            for w, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                offset = w * width + t * thickness
                # Intersect the incoming segment's four longitudinal edges
                # with the common bisector plane to form a true miter.
                offset -= incoming * (normal.dot(offset) / projection)
                corners.append(point + offset)
            sections.append(Wire.make_polygon(corners, close=True))
        segments = [Solid.make_loft([a, b], ruled=True) for a, b in pairwise(sections)]
        # One n-ary union also merges the intermeshed belt envelopes in the
        # installed clamp, where the route intentionally overlaps itself.
        return segments[0].fuse(*segments[1:]) if len(segments) > 1 else segments[0]


if __name__ == "__main__":
    from hardware.assembly.belt_routing import motor_path

    for motor in ("A", "B"):
        Belt(path=motor_path(motor), name=f"motor_{motor.lower()}").export()
