"""Check procedure cameras and the drawings they produce."""

import math

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from build123d import Axis, Compound, Edge, GeomType, ShapeList
from shapely.geometry import Point

from hardware import check
from hardware.assembly import base
from hardware.assembly.annotation import features, geometry
from hardware.assembly.base import BaseAssembly
from hardware.assembly.dispatch import load_class
from hardware.assembly.projection import FRONT, Camera, camera_view, drawing_geometry
from hardware.parts.standard.belt import Belt, belt_thickness, belt_width
from hardware.scheme import NAMED_VIEW_TAGS


def test_static_view_shortcuts_match_the_exported_assembly_constants():
    exported = {name: tag for name, tag in vars(base).items() if "_CAM" in name}
    assert exported == NAMED_VIEW_TAGS


@pytest.mark.parametrize(
    "tag", [("assembled", True), ("assembled", 0.5), ("assembled", [])]
)
def test_renderer_reports_invalid_camera_tags(tag):
    assembly = BaseAssembly()
    assembly.views = [tag]
    with pytest.raises(ValueError, match=r"BaseAssembly\.views: unknown view tag"):
        _ = assembly.view_indices


def test_static_views_agree_with_both_runtime_variants():
    findings, declarations = check.check_procedures()
    assert not findings
    for stem, declared in declarations.items():
        cls = load_class(stem)
        for variant in ("assembled", "exploded"):
            assembly = cls(exploded=variant == "exploded")
            expected = (
                set(range(len(assembly.cameras)))
                if declared is None
                else {index for name, index in declared if name == variant}
            )
            assert set(assembly.view_indices) == expected, (stem, variant)


def test_belt_view_hides_shallow_joins_but_keeps_both_ends() -> None:
    points = [(0, 0, 0), (20, 0, 0), (40, 0.35, 0), (60, 0.35, 0)]
    belt = Belt((point, None) for point in points).build()
    model = Compound(children=[Compound(children=[belt])])

    def cross_lines(shape: Compound) -> list[float]:
        visible, _ = shape.project_to_viewport((0, -100, 0), look_at=(0, 0, 0))
        return sorted(
            e.center().X for e in visible if e.length == pytest.approx(belt_thickness)
        )

    drawing = drawing_geometry(model, FRONT)
    assert cross_lines(drawing) == pytest.approx([0, 60])
    assert len(cross_lines(model)) == 4


def test_belt_fold_keeps_its_silhouette_without_facet_lines() -> None:
    # The return loop in the clamp turns 180 degrees in 10-degree steps.
    points = [(-5.0, 0, -10.0)]
    for degrees in range(-90, 91, 10):
        angle = math.radians(degrees)
        points.append((5 * math.sin(angle), 0, 5 * math.cos(angle)))
    points.append((5, 0, -10))
    belt = Belt((point, None) for point in points).build()
    camera = Camera(90, 0)
    drawing = drawing_geometry(Compound(children=[belt]), camera)
    visible, _ = drawing.project_to_viewport(camera * 100, camera.up, look_at=(0, 0, 0))
    # Only the open end and the tip of the fold span the belt width.
    cross_lines = sorted(
        e.center().Y for e in visible if e.length == pytest.approx(belt_width)
    )
    bounds = belt.bounding_box()
    assert cross_lines == pytest.approx([bounds.min.Z, bounds.max.Z])


def test_wiring_view_shows_x_and_y1_pins_above_the_installed_drivers() -> None:
    from hardware.assembly.procedures.wire_10_tmc2209 import WI10Tmc2209

    assembly = WI10Tmc2209()
    model = assembly.build()
    projection = geometry.Projection(camera_view(model, assembly.cameras[1]))
    drivers = features.occlusion_region(
        model, projection, "Tmc2209|MksBoard/driver_slot"
    )
    sockets = geometry.select_parts(model, "MksBoard/X-Motor|MksBoard/Y1-Motor")
    assert len(sockets) == 2
    for socket in sockets:
        # The pin tips are the horizontal faces one level below the socket rim.
        faces = geometry.world_shape(socket).faces().filter_by(Axis.Z)
        tips = faces.group_by(Axis.Z)[-2]
        assert len(tips) == 4
        for tip in tips:
            for corner in tip.vertices():
                assert not drivers.covers(Point(projection.point(corner.center())))


def test_solenoid_view_drops_spline_dots_but_keeps_short_lines(tmp_path, monkeypatch):
    from hardware.assembly.procedures.tapz_10_solenoid_tip import TZ10SolenoidTip

    # Simulate the tiny spline left by hidden-line removal at a coil bend.
    dot = Edge.make_spline([(0, 0), (0.008, 0.001), (0.016, 0)])
    curve = Edge.make_spline([(1, 0), (2, 1), (3, 0)])
    line = Edge.make_line((4, 0), (4.002, 0))
    monkeypatch.setattr(
        TZ10SolenoidTip, "build", lambda self: Compound(children=[line])
    )
    monkeypatch.setattr(
        Compound,
        "project_to_viewport",
        lambda *args, **kwargs: (ShapeList([dot, curve, line]), ShapeList()),
    )
    monkeypatch.setattr(base, "RENDER_WORK_DIR", tmp_path / "checkpoints")
    svg = tmp_path / "tip.svg"
    monkeypatch.setattr(TZ10SolenoidTip, "svg_path", lambda self, index=None: svg)
    TZ10SolenoidTip().render()
    text = svg.read_text(encoding="utf-8")
    assert text.count("<path ") == 1
    assert text.count("<line ") == 1


def test_pulley_view_hides_the_hub_seam_at_the_set_screw() -> None:
    from hardware.assembly.procedures.fastener_30_pulley import FA30Pulley

    def seam_count(shape: Compound) -> int:
        # Looking into the +X screw, the hub seam runs vertically above and below it.
        visible, _ = shape.project_to_viewport((100, 0, 0), look_at=(0, 0, 0))
        return sum(abs(e.center().X) < 1e-6 for e in visible.filter_by(Axis.Y))

    model = FA30Pulley().build()
    drawing = drawing_geometry(model, Camera(90, 0))
    assert seam_count(drawing) == 0
    assert seam_count(model) == 2


def test_camera_nut_shows_only_the_front_of_the_bore() -> None:
    from hardware.assembly.procedures.camera_10_bracket import Camera10Bracket

    bracket = Camera10Bracket()
    model = bracket.build()
    camera = bracket.cameras[0]
    view = camera_view(model, camera)
    [nut] = geometry.select_parts(model, "Nut")
    face = nut.faces().sort_by(Axis.X)[0]
    bore = min(e.radius for e in face.edges().filter_by(GeomType.CIRCLE))
    x, y = geometry.Projection(view).point(face.center())
    visible, _ = drawing_geometry(model, camera).project_to_viewport(*view)
    # The stud hides the back half of the hole. Ignore the nut's outer rim.
    heights = [
        e.center().Y + y
        for e in visible.filter_by(GeomType.ELLIPSE)
        if abs(e.arc_center.X - x) < 1e-5
        and abs(e.arc_center.Y + y) < 1e-5
        and e.geom_adaptor().Ellipse().MajorRadius() == pytest.approx(bore)
    ]
    assert min(heights) < -0.5
    assert max(heights) < 0.02


def test_foot_nut_seats_only_in_the_frame_drawing() -> None:
    from hardware.assembly.procedures.frame_40_bumper_tnut import FR40BumperTnut

    foot = FR40BumperTnut().build()
    bumper, nut, _ = foot.children
    seat = bumper.bounding_box().max.Z
    loose = nut.bounding_box()
    assert seat < loose.min.Z
    standalone = drawing_geometry(foot, FRONT).bounding_box()
    assert pytest.approx(loose.max.Z) == standalone.max.Z

    frame = drawing_geometry(Compound(children=[foot]), FRONT)
    installed = frame.solids()[1].bounding_box()
    assert pytest.approx(seat) == installed.min.Z
    assert pytest.approx(loose.min.Z) == nut.bounding_box().min.Z
