"""Rendering regressions for routing artwork and its electrical connections."""

from xml.etree import ElementTree as ET

import pytest

from pcb.tools.board_explorer import footprint_pads, routing_art, routing_ruler
from pcb.tools.inspection_views import (
    SVG,
    board_bounds,
    board_edges,
    boxes_overlap,
    component_boxes,
    component_reference,
    place_labels,
)
from pcb.tools.kicad_board import Footprint
from tests.support.assertions import present

type Box = tuple[float, float, float, float]


def label_box(group: ET.Element) -> Box:
    left, top, right, bottom = map(float, group.attrib["data-box"].split())
    return left, top, right, bottom


def test_reference_labels_respect_package_bodies_and_offset_connector(pcb_board):
    frame = (100, 50, 70, 50)
    bodies = component_boxes(pcb_board, frame)
    refs = ("C9", "U3", "R13", "U4", "J3")
    centers = []
    for ref in refs:
        a, b, c, d = bodies[ref]
        centers.append(((a + c) / 2, (b + d) / 2, ref))
    panel = ET.Element(SVG + "svg")
    place_labels(
        panel,
        centers,
        (0, 0, 70, 50),
        size=1.1,
        clearance=0.12,
        spacing=0.24,
        artwork=[],
        footprint_boxes=bodies,
    )
    result = {
        g.attrib["data-label"]: label_box(g) for g in panel.findall(".//*[@data-label]")
    }
    assert set(result) == set(refs)
    for ref, box in result.items():
        assert all(
            not boxes_overlap(box, other)
            for name, other in bodies.items()
            if ref != name
        )
    a, b, c, d = result["J3"]
    # The barrel housing is centred 5.4 mm away from its footprint origin.
    assert ((a + c) / 2, (b + d) / 2) == pytest.approx((63.8, 34.8))
    assert {n.get("data-for") for n in panel.findall(".//*[@data-for]")} == {
        "C9",
        "R13",
    }


@pytest.mark.slow
def test_component_map_labels_and_usb_bank(pcb_board, tmp_path):
    fab = tmp_path / "outline.svg"
    fab.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    bounds = board_bounds(board_edges(pcb_board))
    component_reference(
        tmp_path, pcb_board, bounds, fab, "PCW-MC-01", pcb_board.revision
    )
    svg = ET.parse(tmp_path / "component-reference.svg")
    groups = svg.findall(".//*[@data-label]")
    labels = {g.attrib["data-label"]: g for g in groups}
    assert len(labels) == len(groups)
    assert set(labels) == {
        fp.ref
        for fp in pcb_board.footprints
        if "board_only" not in fp.attributes and not fp.ref.startswith("TP")
    }
    boxes: list[Box] = []
    for ref, group in labels.items():
        assert group.findtext(SVG + "text") == ref
        assert present(group.findtext(SVG + "title")).startswith(ref + " · ")
        box = label_box(group)
        assert not any(boxes_overlap(box, other) for other in boxes), ref
        boxes.append(box)
    bank = [labels[ref].find(SVG + "text") for ref in ("C10", "C11", "C12")]
    assert len({present(t).get("x") for t in bank}) == 1
    top, middle, bottom = (float(present(present(t).get("y"))) for t in bank)
    assert top < middle < bottom


@pytest.mark.parametrize("axis", ["x", "y"])
def test_rulers_measure_from_the_board_edge_inside_a_padded_view(axis):
    ruler = ET.fromstring(routing_ruler(axis, 100, 21.5, 96, 32))
    baseline, *ticks = ruler.findall(SVG + "line")
    offsets = [*range(22), 21.5]
    expected = [f"{100 * (4 + mm) / 32:g}%" for mm in offsets]
    assert [t.get(axis + "1") for t in ticks] == expected
    assert baseline.get(axis + "1") == expected[0]
    assert baseline.get(axis + "2") == expected[-1]
    assert [t.text for t in ruler.findall(SVG + "text")] == [
        "0",
        "10",
        "21.5",
    ]


@pytest.mark.slow  # Builds the complete routing artwork before checking the SVG.
class TestRoutingPad:
    art: ET.Element
    footprints: dict[str, Footprint]
    fitted: dict[str, str]
    by_id: dict[str, ET.Element]

    @pytest.fixture(scope="class", autouse=True)
    def setup_artwork(self, pcb_board, pcb_catalog):
        cls = type(self)
        cls.footprints = {fp.ref: fp for fp in pcb_board.footprints}
        cls.fitted = {
            fp.ref: pcb_catalog[fp.fields["LCSC"]]["Component"]
            for fp in pcb_board.footprints
            if not fp.attributes.intersection({"board_only", "dnp"})
        }
        cls.art = routing_art(pcb_board, cls.fitted, set())
        cls.by_id = {el.attrib["id"]: el for el in cls.art.iter() if el.get("id")}

    def runs(self, net):
        return self.art.findall(SVG + f'g[@data-net="{net}"]')

    def describe_contact(self, key):
        el = self.by_id[key]
        if el.get("class") == "land":
            return key.removeprefix("pad-").rsplit("-", 1)[0], el.get("data-pin")
        if el.get("class") == "via":
            return "Via", float(el.attrib["cx"]), float(el.attrib["cy"])
        return (el.get("data-name"),)

    def connection_contacts(self, net, start_pad):
        legs = self.runs(net)
        start = next(g for g in legs if start_pad in g.attrib["data-ends"].split())
        connection = start.get("data-connection")
        selected = [g for g in legs if g.get("data-connection") == connection]
        assert sum(g.get("tabindex") == "0" for g in selected) == 1
        return {key for g in selected for key in g.attrib["data-ends"].split()}

    def test_board_clearance_matches_on_both_ruler_edges(self):
        left, top, _, _ = map(float, self.art.attrib["viewBox"].split())
        board = self.art.find(SVG + 'rect[@class="substrate"]')
        assert board is not None
        assert float(board.attrib["x"]) - left == pytest.approx(
            float(board.attrib["y"]) - top, abs=5e-08
        )

    def test_trace_geometry_keeps_the_physical_contacts_of_each_leg(self):
        def contacts(trace):
            return {
                self.describe_contact(key) for key in trace.attrib["data-ends"].split()
            }

        ground = [contacts(trace) for trace in self.runs("GND")]
        assert {("C20", "2"), ("Via", 127.45, 75.98)} in ground
        assert {("C8", "2"), ("Junction",)} in ground
        assert {("R37", "2"), ("Via", 140.9, 81.1)} in ground
        motor = {trace.get("class"): trace for trace in self.runs("X_A1")}
        motor_via = ("Via", 123, 82.92)
        assert contacts(motor["trace top"]) == {("U9", "24"), motor_via}
        assert contacts(motor["trace bottom"]) == {("J4", "1"), motor_via}
        assert len(motor["trace top"].findall(SVG + "line")) == 2
        assert {("U5", "2"), ("U4", "3")} in [
            contacts(t) for t in self.runs("USB_DP_CONN")
        ]

    def test_vias_identify_their_net_and_share_a_round_marker(self):
        voltages = {"V3V3": "3.3 V", "V12": "12 V"}
        nets = set()
        for i, via in enumerate(self.art):
            if via.get("class") != "via":
                continue
            net = via.attrib["data-net"]
            nets.add(net)
            assert via.get("aria-label") == f"{voltages.get(net, net)} via"
            assert via.get("role") == "button" and via.get("tabindex") == "0"
            drill = self.art[i + 1]
            assert via.tag == drill.tag == SVG + "circle"
            assert drill.get("class") == "hole"
            assert (drill.get("cx"), drill.get("cy")) == (via.get("cx"), via.get("cy"))
        assert {"V3V3", "V12", "GND", "X_A1"} <= nets

    def test_test_points_have_selectable_pads_and_reference_labels(self):
        for ref, fp in self.footprints.items():
            if not ref.startswith("TP"):
                continue
            hit = self.by_id[ref]
            assert hit.get("class") == "part-hit" and hit.get("href") == f"#{ref}"
            assert hit.get("aria-label") == f"{ref}, Test point"
            assert f"fill-{ref}" not in self.by_id
            (label,) = self.by_id[f"caption-{ref}"]
            assert label.get("class") == "ref-label" and label.text == ref
            assert abs(float(present(label.get("y"))) - fp.xy[1]) <= 2

    def test_package_bodies_follow_the_fabrication_outline(self, subtests):
        polygon = SVG + 'polygon[@class="package-body"]'
        for group in self.art.findall(SVG + 'g[@class="footprint"]'):
            ref = group.get("data-ref")
            if ref not in self.fitted:
                continue
            with subtests.test(ref=ref):
                fab = group.find(SVG + 'g[@class="body-art"]')
                face = self.by_id[f"fill-{ref}"].find(polygon)
                assert fab is not None
                assert face is not None
                assert face.get("transform") == fab.get("transform")

        # Both the small resistor and the off-centre DC jack must follow
        # their bodies rather than the pad extent, mounting tabs or hit margin.
        for ref, expected in (
            ("R11", (-0.8, -0.4125, 0.8, 0.4125)),
            ("J3", (-5.25, -1.2, 5.25, 12)),
        ):
            with subtests.test(ref=ref):
                points = self.by_id[f"fill-{ref}"].find(polygon)
                assert points is not None
                coords = list(map(float, points.attrib["points"].split()))
                xs, ys = coords[::2], coords[1::2]
                assert (min(xs), min(ys), max(xs), max(ys)) == expected

    def test_component_fills_are_below_all_copper_and_drills(self):
        order = [el.get("class") for el in self.art.iter()]
        fills = [
            i
            for i, name in enumerate(order)
            if name in {"component-center", "package-body"}
        ]
        copper = {"trace top", "trace bottom", "via", "land", "hole", "thermal-cap"}
        assert order.index("substrate") < min(fills)
        assert max(fills) < min(i for i, name in enumerate(order) if name in copper)

    def test_component_colour_sits_between_the_two_metal_lands(self):
        def center_of(ref):
            return self.by_id[f"fill-{ref}"].find(
                SVG + 'path[@class="component-center"]'
            )

        for ref, kind in (
            ("R13", "resistor"),
            ("R32", "resistor"),
            ("C5", "capacitor"),
            ("C22", "capacitor"),
            ("D1", "led"),
        ):
            center = center_of(ref)
            assert center is not None and center.get("data-kind") == kind
            pads = self.footprints[ref].pads
            ends = center.attrib["d"].removeprefix("M").split("L")
            for end, pad in zip(ends, pads, strict=True):
                assert tuple(map(float, end.split())) == pytest.approx(pad.xy)
            assert (
                0 < float(center.attrib["stroke-width"]) < min(p.size[1] for p in pads)
            )
        for ref in ("D6", "D7", "D2", "F1"):
            assert center_of(ref) is None

    def test_routing_labels_stay_close_to_their_footprints(self, subtests):
        for ref in ("R2", "C2"):
            label = self.by_id["caption-" + ref].find(SVG + "text")
            fp = self.footprints[ref]
            assert label is not None
            assert abs(float(label.attrib["x"]) - fp.xy[0]) <= 2
            assert abs(float(label.attrib["y"]) - fp.xy[1]) <= 2

        for ref in ("J4", "J5"):
            with subtests.test(ref=ref):
                housing = self.by_id[ref].find(SVG + "rect")
                name, designator = self.by_id["caption-" + ref]
                assert housing is not None
                center = float(housing.attrib["x"]) + float(housing.attrib["width"]) / 2
                bottom = float(housing.attrib["y"]) + float(housing.attrib["height"])
                assert float(name.attrib["x"]) == pytest.approx(center, abs=5e-08)
                assert 0 < float(name.attrib["y"]) - bottom <= 1
                assert name.attrib["y"] == designator.attrib["y"]
                assert float(designator.attrib["x"]) > center

    def selected_endpoints(self, net, start_pad):
        return {
            self.describe_contact(key)
            for key in self.connection_contacts(net, start_pad)
            if not key.startswith("node-")
        }

    def test_signal_selection_follows_branches_and_plane_returns_stay_local(self):
        assert self.selected_endpoints("DRIVERS_DISABLE", "pad-U8-3") == {
            ("U8", "4"),
            ("R35", "2"),
            ("U9", "2"),
            ("U10", "2"),
            ("TP14", "1"),
        }
        assert self.selected_endpoints("X_A1", "pad-U9-27") == {
            ("U9", "24"),
            ("J4", "1"),
            ("Via", 123, 82.92),
        }
        # J2 and D2 use the same ground via. Each wire has its own local pair.
        diode_return = self.selected_endpoints("GND", "pad-D2-1")
        (shared_via,) = (contact for contact in diode_return if contact[0] == "Via")
        assert diode_return == {("D2", "2"), shared_via}
        assert self.selected_endpoints("GND", "pad-J2-1") == {("J2", "2"), shared_via}

    def test_buck_output_selection_reaches_the_feedback_and_both_plane_vias(self):
        pins = {"pad-L1-1", "pad-C3-0", "pad-C4-0", "pad-R2-0", "pad-C2-0"}
        contacts = self.connection_contacts("V3V3", "pad-C4-0")
        assert {end for end in contacts if end.startswith("pad-")} == pins
        assert {self.describe_contact(end) for end in contacts - pins} == {
            ("Via", 105.225, 64.643),
            ("Via", 106.325, 64.643),
        }

    def test_regulator_trace_selection_follows_each_physical_connection(self, subtests):
        for net, start, contacts in (
            ("V12", "pad-U1-2", {("U1", "3"), ("C5", "1"), ("Via", 111.84, 62.87)}),
            ("BUCK_SW", "pad-U1-1", {("U1", "2"), ("L1", "1"), ("C1", "2")}),
            ("BUCK_BST", "pad-U1-5", {("U1", "6"), ("C1", "1")}),
            (
                "Net-(U1-FB)",
                "pad-U1-3",
                {("U1", "4"), ("C2", "2"), ("R2", "2"), ("R1", "1")},
            ),
            ("GND", "pad-U1-0", {("U1", "1"), ("R1", "2")}),
        ):
            with subtests.test(net=net):
                assert self.selected_endpoints(net, start) == contacts

    def test_thermal_arrays_stay_visible_above_the_exposed_pad(self, subtests):
        for ref, count in (("U3", 12), ("U9", 16), ("U10", 16), ("J3", 0)):
            pads = self.footprints[ref].pads
            drills = [p for p in pads if p.drill[0]]
            capped = {(*p.xy, p.drill[0]) for p in drills} if count else set()
            for order in (pads, list(reversed(pads))):
                with subtests.test(ref=ref):
                    group = ET.Element("g")
                    footprint_pads(group, order, capped)
                    last_land = max(
                        i for i, n in enumerate(group) if n.get("class") == "land"
                    )
                    features = list(group)[last_land + 1 :]
                    assert len(features) == len(drills)
                    caps = [n for n in features if n.get("class") == "thermal-cap"]
                    assert len(caps) == count
                    assert {
                        (
                            float(n.attrib["cx"]),
                            float(n.attrib["cy"]),
                            2 * float(n.attrib["r"]),
                        )
                        for n in caps
                    } == capped
                    assert (
                        sum(n.get("class") == "hole" for n in features)
                        == len(drills) - count
                    )
