"""Verify model inputs and internal features a STEP validity check can miss."""

import math
from itertools import pairwise

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from build123d import Axis, GeomType

from hardware.parts.standard import board, pulley, solenoid
from hardware.parts.standard.belt import Belt, _expand_wraps
from hardware.parts.standard.extrusion import Extrusion2040
from hardware.parts.standard.mgn9h import MGN9H
from hardware.parts.standard.mgn9h_spec import rail_hole_count
from hardware.parts.standard.screw import Screw
from hardware.parts.standard.teflon import Teflon


@pytest.mark.parametrize("length", [0, -1, math.nan, math.inf, True])
def test_nonphysical_lengths_are_rejected_before_modeling(length: float) -> None:
    with pytest.raises(ValueError, match="length"):
        Extrusion2040(length)
    with pytest.raises(ValueError, match="length"):
        Screw("SHCS", "M3", length)
    with pytest.raises(ValueError, match="rail_length"):
        rail_hole_count(length)
    with pytest.raises(ValueError, match="rail_length"):
        MGN9H(length)


def test_tube_requires_a_positive_wall_thickness() -> None:
    with pytest.raises(ValueError, match="inner diameter"):
        Teflon(od=4, id=4)


@pytest.mark.parametrize("position", [False, True, -0.1, 1.5, math.nan])
def test_slider_position_requires_a_fraction_of_the_rail(position: float) -> None:
    with pytest.raises(ValueError, match="slider_position"):
        MGN9H(slider_position=position)


@pytest.mark.parametrize(
    "kind,toothed", [("pulley", True), ("idler", True), ("idler", False)]
)
def test_gt2_tooth_profile(kind: str, toothed: bool) -> None:
    wheel = pulley.Pulley2GT20T(kind, toothed).build()
    assert wheel.is_valid
    faces = wheel.faces().filter_by(GeomType.CYLINDER)
    groove = pytest.approx(pulley.groove_radius)
    tip = pytest.approx(pulley.tooth_tip_radius)
    roots = [f.center() for f in faces if f.radius == groove]
    assert len(roots) == (20 if toothed else 0)
    assert sum(f.radius == tip for f in faces) == 2 * len(roots)
    for root in roots:
        depth = pulley.pitch_radius - math.hypot(root.X, root.Y)
        assert depth == pytest.approx(0.76)


@pytest.mark.parametrize("dz", [0, 1e-7, -1e-7])
def test_nearly_straight_belt_does_not_wrap_a_full_turn(dz: float) -> None:
    points = _expand_wraps([((0, 0), None), ((10, 0), 2), ((20, 0, dz), None)])
    # Even collinear waypoints require a short arc between the tangent points.
    assert sum(math.dist(a, b) for a, b in pairwise(points)) < 21
    wraps_below = dz >= 0
    assert all((z < 0) == wraps_below for _, _, z in points[1:-1])
    for (ax, _, az), (bx, _, bz) in pairwise(points):
        dx, delta_z = bx - ax, bz - az
        distance = abs((ax - 10) * delta_z - az * dx) / math.hypot(dx, delta_z)
        assert distance == pytest.approx(2)


@pytest.mark.parametrize("delta", [-1e-8, 0, 1e-8])
def test_coincident_tangents_do_not_add_an_extra_turn(delta: float) -> None:
    points = _expand_wraps(
        [
            ((0, 0, 10), None),
            ((0, 0, 0), 2 + delta),
            ((10, 0, 0), 2),
            ((20, 0, 0), 2 + delta),
            ((20, 0, 10), None),
        ]
    )
    [middle] = [point for point in points if 5 < point[0] < 15]
    assert middle == pytest.approx((10, 0, -2))


def test_belt_wrap_requires_a_well_defined_tangent() -> None:
    with pytest.raises(ValueError, match="distinct"):
        _expand_wraps([((0, 0), None), ((0, 1), 2), ((20, 0, 1), None)])
    with pytest.raises(ValueError, match="radius"):
        _expand_wraps([((0, 0), None), ((10, 0), -1), ((20, 0, 1), None)])
    with pytest.raises(ValueError, match="no straight tangent"):
        _expand_wraps([((0, 0), None), ((1, 0), 2), ((20, 0, 1), None)])
    with pytest.raises(ValueError, match="step_deg"):
        _expand_wraps([((0, 0), None), ((10, 0), None)], step_deg=True)


def test_cached_belt_cannot_mask_boolean_dimensions() -> None:
    # These routes compare equal as Python tuples, even with different types.
    start = ((0, 0), None)
    end = ((10, 0, 10), None)
    Belt([start, ((10, 0), 1), end]).build()
    with pytest.raises(ValueError, match="radius"):
        Belt([start, ((10, 0), True), end]).build()
    with pytest.raises(ValueError, match="coordinates"):
        Belt([start, ((10, False), 1), end]).build()


def test_connector_contacts_reach_their_housings() -> None:
    header = board._xh_header(4)
    jack = board._dc_jack()
    usb = board._usb_b()
    for connector in (header, jack, usb):
        assert connector.is_valid
        assert len(connector.solids()) == 1

    # XH pins sit inside the shroud and the front contacts reach their mouths.
    assert pytest.approx(6) == header.bounding_box().max.Z
    pin_centers = sorted(
        face.center().X for face in header.faces() if math.isclose(face.center().Z, 5.5)
    )
    assert [b - a for a, b in pairwise(pin_centers)] == pytest.approx([2.54] * 3)
    for x in pin_centers:
        assert header.is_inside((x, 0, 5))
        assert not header.is_inside((x, 0, 5.8))
    assert jack.is_inside((0, -6.9, 5.5))
    assert usb.is_inside((0, -8.1, 7.5))


def test_solenoid_plunger_remains_continuous_through_collar() -> None:
    model = solenoid.Solenoid().build()
    assert model.is_valid
    z = solenoid.outer_h / 2 + solenoid.rod_height - solenoid.ring_z_from_top
    y = -solenoid.depth / 2
    (rod,) = [s for s in model.solids() if s.is_inside((0, y, z - 1))]
    assert rod.is_inside((0, y, z))
    assert rod.is_inside((0, y, z + 0.75))
    assert rod.is_inside(((solenoid.rod_diameter + solenoid.ring_od) / 4, y, z))


def test_solenoid_spring_tapers_from_housing_to_retaining_clip() -> None:
    model = solenoid.Solenoid().build()
    [spring] = [part for part in model.children if part.label == "Spring"]
    assert spring.is_valid and len(spring.solids()) == 1
    bottom, top = spring.faces().filter_by(GeomType.PLANE).sort_by(Axis.Z)
    axis_y = -solenoid.depth / 2
    assert bottom.bounding_box().max.Y - axis_y == pytest.approx(6.30)
    assert axis_y - top.bounding_box().min.Y == pytest.approx(3.72)
    assert axis_y - top.bounding_box().max.Y > solenoid.rod_diameter / 2

    housing = solenoid.outer_h / 2
    clip = housing + solenoid.rod_height - solenoid.ring_z_from_top
    bounds = spring.bounding_box()
    extent = (bounds.min.Z, bounds.max.Z)
    assert extent == pytest.approx((housing, clip - solenoid.ring_thick / 2))


def test_solenoid_leads_curve_from_the_coil_to_downward_tips() -> None:
    model = solenoid.Solenoid().build()
    [leads] = [part for part in model.children if part.label == "leads"]
    center = (0, -solenoid.depth / 2, solenoid.wire_z)
    tip_y = -solenoid.depth - solenoid.wire_length
    tip_z = solenoid.wire_z - solenoid.wire_drop
    offsets = (-solenoid.wire_x_offset, solenoid.wire_x_offset)
    for lead, x in zip(leads.solids().sort_by(Axis.X), offsets, strict=True):
        assert lead.distance_to(center) == pytest.approx(solenoid.cyl_radius)
        # Stay level at the shell and round the bend outside it.
        assert lead.is_inside((x, -solenoid.depth, solenoid.wire_z))
        assert lead.distance_to((x, tip_y, solenoid.wire_z)) > solenoid.wire_radius
        [tip] = lead.faces().filter_by(GeomType.PLANE)
        assert tuple(tip.center()) == pytest.approx((x, tip_y, tip_z))
        assert tuple(tip.normal_at()) == pytest.approx((0, 0, -1))
