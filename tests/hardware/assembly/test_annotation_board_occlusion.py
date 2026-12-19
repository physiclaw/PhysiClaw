"""Check the visible boundaries of controller and driver highlights."""

import pytest
from build123d import Axis
from shapely.geometry import Point

from hardware.assembly.annotation import features, geometry, specs
from hardware.assembly.dispatch import load_class
from hardware.assembly.projection import camera_view
from hardware.scheme import SVG_NAME_RE


def _board_view(name):
    figure = next(f for f in specs.FIGURES.values() if f.name == name)
    view = SVG_NAME_RE.fullmatch(figure.filename)
    assert view
    assembly = load_class(view["stem"])(exploded=view["variant"] == "exploded")
    root = assembly.build()
    camera = assembly.cameras[int(view["cam"])]
    projection = geometry.Projection(camera_view(root, camera))
    regions = features.highlight_regions(
        figure.highlights, visible_root=root, assembled_root=root, projection=projection
    )
    return root, projection, {h.part: region for h, region in regions}


@pytest.mark.parametrize(
    "name,plates,visible_point",
    [
        ("pcb_holder_mount_cam0", "**/MotorBracket", (-30, -180)),
        ("pcb_face", "**/MotorBracket", (-20, -185)),
        ("tube_holder_mount", "**/FlatBracket|**/MotorBracket", (-65, -169)),
    ],
)
def test_board_highlights_stop_at_foreground_plates(name, plates, visible_point):
    root, projection, regions = _board_view(name)
    [region] = regions.values()
    foreground = features.occlusion_region(root, projection, plates)
    # The visible upper body remains colored; its hidden tips do not paint
    # over the rounded motor plates and corner bracket at the frame edge.
    assert region.covers(Point(visible_point))
    assert region.intersection(foreground).area < 1e-8


def test_board_tint_stops_at_the_mounting_screws():
    _, _, regions = _board_view("pcb_fasteners")
    screws = regions["Screw_BHCS_M3*"]
    assert len(screws.geoms) == 4
    assert regions["MksBoard"].intersection(screws).area < 1e-8


def test_installed_driver_highlight_covers_every_pin_tip():
    root, projection, regions = _board_view("driver_carrier")
    [region] = regions.values()
    pins = geometry.select_parts(root, "Tmc2209/pins")
    assert len(pins) == 2
    for module in pins:
        faces = geometry.world_shape(module).faces()
        bottoms, tips = faces.filter_by(Axis.Z).group_by(Axis.Z)
        assert len(tips) == 16
        for corner in tips.vertices():
            assert region.distance(Point(projection.point(corner.center()))) < 0.01
        # The pin ends inside the sockets must stay out of the highlight.
        lowest = max(
            (projection.point(f.center()) for f in bottoms), key=lambda p: p[1]
        )
        assert not region.covers(Point(lowest))
