"""Rendering regressions for routing artwork and its electrical connections."""

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from pcb.tools.board_explorer import footprint_pads, routing_art, routing_ruler
from pcb.tools.inspection_views import SVG
from pcb.tools.kicad_board import Board, Footprint

PCB = Path(__file__).resolve().parents[2] / "pcb"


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
    by_id: dict[str, ET.Element]

    @classmethod
    def setup_class(cls):
        board = Board(PCB / "kicad/PCW-MC-01.kicad_pcb")
        cls.footprints = {fp.ref: fp for fp in board.footprints}
        fitted = {
            fp.ref: fp.fields["Value"]
            for fp in board.footprints
            if not fp.attributes.intersection({"board_only", "dnp"})
        }
        cls.art = routing_art(board, fitted, set())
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
        assert {("C32", "2"), ("Via", 127.45, 75.98)} in ground
        assert {("R19", "2"), ("Junction",)} in ground
        motor = {trace.get("class"): trace for trace in self.runs("X_A1")}
        motor_via = ("Via", 123, 82.92)
        assert contacts(motor["trace top"]) == {("U5", "24"), motor_via}
        assert contacts(motor["trace bottom"]) == {("J3", "1"), motor_via}
        assert len(motor["trace top"].findall(SVG + "line")) == 2
        assert {("U3", "2"), ("U4", "3")} in [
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

    def test_package_bodies_follow_the_fabrication_outline(self, subtests):
        polygon = SVG + 'polygon[@class="package-body"]'
        for group in self.art.findall(SVG + 'g[@class="footprint"]'):
            if group.find(SVG + 'a[@class="part-hit"]') is None:
                continue
            ref = group.get("data-ref")
            with subtests.test(ref=ref):
                fab = group.find(SVG + 'g[@class="body-art"]')
                face = self.by_id[f"fill-{ref}"].find(polygon)
                assert fab is not None
                assert face is not None
                assert face.get("transform") == fab.get("transform")

        # Both the small resistor and the off-centre, chamfered DC jack must follow
        # their bodies rather than the pad extent, mounting tabs or hit margin.
        for ref, expected in (
            ("R2", (-0.8, -0.4125, 0.8, 0.4125)),
            ("J1", (-4.5, -0.7, 4.5, 13.7)),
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
            ("R47", "resistor"),
            ("C2", "capacitor"),
            ("C1", "capacitor"),
            ("D3", "led"),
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
        for ref in ("D1", "D2", "D4", "F1"):
            assert center_of(ref) is None
        assert "fill-TP1" not in self.by_id

    def test_routing_labels_stay_close_to_their_footprints(self, subtests):
        for ref in ("R43", "C35"):
            label = self.by_id["caption-" + ref].find(SVG + "text")
            fp = self.footprints[ref]
            assert label is not None
            assert abs(float(label.attrib["x"]) - fp.xy[0]) <= 2
            assert abs(float(label.attrib["y"]) - fp.xy[1]) <= 2

        for ref in ("J3", "J4"):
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

    def test_signal_selection_follows_branches_and_plane_returns_stay_local(self):
        def selection(net, start_pad):
            return {
                self.describe_contact(key)
                for key in self.connection_contacts(net, start_pad)
                if not key.startswith("node-")
            }

        assert selection("DRIVERS_DISABLE", "pad-U9-3") == {
            ("U9", "4"),
            ("R9", "2"),
            ("U5", "2"),
            ("U6", "2"),
            ("TP5", "1"),
        }
        assert selection("X_A1", "pad-U5-27") == {
            ("U5", "24"),
            ("J3", "1"),
            ("Via", 123, 82.92),
        }
        # J5 and D4 use the same ground via. Each wire has its own local pair.
        assert selection("GND", "pad-J5-1") == {("J5", "2"), ("Via", 103.4, 70.45)}
        assert selection("GND", "pad-D4-1") == {("D4", "2"), ("Via", 103.4, 70.45)}

    def test_buck_output_selection_reaches_the_feedback_and_both_plane_vias(self):
        pins = {"pad-L1-1", "pad-C4-0", "pad-C5-0", "pad-R43-0", "pad-C35-0"}
        contacts = self.connection_contacts("V3V3", "pad-C5-0")
        assert {end for end in contacts if end.startswith("pad-")} == pins
        assert {self.describe_contact(end) for end in contacts - pins} == {
            ("Via", 104.17, 63.43),
            ("Via", 105.27, 63.43),
        }

    def test_thermal_arrays_stay_visible_above_the_exposed_pad(self, subtests):
        for ref, count in (("U2", 12), ("U5", 16), ("U6", 16), ("J1", 0)):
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
