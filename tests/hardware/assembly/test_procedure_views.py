"""Check procedure cameras and the drawings they produce."""

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from build123d import Axis, Compound, Edge, ShapeList
from shapely.geometry import Point

from hardware import check
from hardware.assembly import base
from hardware.assembly.annotation import features, geometry
from hardware.assembly.base import BaseAssembly
from hardware.assembly.dispatch import load_class
from hardware.assembly.projection import camera_view, without_belt_seams
from hardware.parts.standard.belt import Belt, belt_thickness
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

    drawing = without_belt_seams(model)
    assert cross_lines(drawing) == pytest.approx([0, 60])
    assert len(cross_lines(model)) == 4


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
    dot = Edge.make_spline([(0, 0), (0.001, 0.001), (0.002, 0)])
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
