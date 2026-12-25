"""Rendering regressions for routing artwork and its electrical connections."""

from collections import defaultdict
from collections.abc import Iterator
from itertools import pairwise
from math import dist
from xml.etree import ElementTree as ET

import pytest

from pcb.tools.board_explorer import footprint_pads, routing_art, routing_ruler
from pcb.tools.board_routes import board_routes, pad_id
from pcb.tools.inspection_views import (
    SVG,
    Box,
    Line,
    board_bounds,
    board_edges,
    boxes_overlap,
    component_boxes,
    component_reference,
    line_intersects_box,
    lines_intersect,
    place_labels,
)
from pcb.tools.kicad_board import Footprint, Pad, Point, children, point_value
from pcb.tools.route_flow import R5_PINS, REFERENCE_PINS
from tests.support.assertions import present


def label_box(group: ET.Element) -> Box:
    left, top, right, bottom = map(float, group.attrib["data-box"].split())
    return left, top, right, bottom


def via_center(via: ET.Element) -> Point:
    return float(via.attrib["cx"]), float(via.attrib["cy"])


def trace_lines(trace: ET.Element) -> Iterator[Line]:
    for line in trace.findall(SVG + "line"):
        yield (
            (float(line.attrib["x1"]), float(line.attrib["y1"])),
            (float(line.attrib["x2"]), float(line.attrib["y2"])),
        )


@pytest.mark.parametrize(
    ("name", "references"), [("PCW-MC-01", REFERENCE_PINS), ("PCW-MC-R5", R5_PINS)]
)
def test_flow_runs_follow_copper_in_contact_order(name, references, load_board):
    pcb_board = load_board(name)
    routes, markers = board_routes(pcb_board)
    vias = {
        f"via-{i}": point_value(via, "at")
        for i, via in enumerate(children(pcb_board.tree, "via"))
    }
    pads = {
        pad_id(fp.ref, i): pad
        for fp in pcb_board.footprints
        for i, pad in enumerate(fp.pads)
    }
    pin_nets = {
        f"{fp.ref}.{pad.number}": pad.net
        for fp in pcb_board.footprints
        for pad in fp.pads
    }
    for net in {route.net for route in routes} - {"GND"}:
        assert pin_nets[references[net]] == net
    for route in routes:
        for first, second in pairwise(route.segments):
            assert first[1] == second[0]
        for contact, point in route.contact_points():
            if contact in pads:
                assert pads[contact].edge_distance(point) <= 1e-6
            elif contact in markers:
                assert markers[contact][0] == point
            else:
                assert vias[contact] == point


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
@pytest.mark.parametrize(
    ("name", "usb", "motor_caps"),
    [
        (
            "PCW-MC-01",
            ("C10", "C11", "C12"),
            ("C26", "C27", "C28", "C33", "C34", "C35"),
        ),
        (
            "PCW-MC-R5",
            ("R14", "R15", "C17", "C18"),
            ("C31", "C32", "C33", "C37", "C38", "C39"),
        ),
    ],
)
def test_component_map_labels(load_board, tmp_path, name, usb, motor_caps):
    pcb_board = load_board(name)
    fab = tmp_path / "outline.svg"
    fab.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    bounds = board_bounds(board_edges(pcb_board))
    component_reference(tmp_path, pcb_board, bounds, fab)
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
    leaders: list[Line] = []
    for ref, group in labels.items():
        for line in trace_lines(group):
            assert not any(line_intersects_box(line, box) for box in boxes), ref
            assert not any(lines_intersect(line, other) for other in leaders), ref
            leaders.append(line)

    def positions(refs, axis):
        return [
            float(present(labels[ref].find(SVG + "text")).attrib[axis]) for ref in refs
        ]

    assert len(set(positions(usb, "x"))) == 1
    assert all(a < b for a, b in pairwise(positions(usb, "y")))
    assert len(set(positions(motor_caps, "y"))) == 1
    assert all(a < b for a, b in pairwise(positions(motor_caps, "x")))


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

    def runs(self, net: str) -> list[ET.Element]:
        return self.art.findall(SVG + f'g[@data-net="{net}"]')

    def describe_contact(self, key):
        el = self.by_id[key]
        if el.get("class") == "land":
            return key.removeprefix("pad-").rsplit("-", 1)[0], el.get("data-pin")
        if el.get("class") == "via":
            return "Via", *via_center(el)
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

    def test_flow_reaches_the_intended_pins(self) -> None:
        edges: defaultdict[str, defaultdict[Point, set[Point]]] = defaultdict(
            lambda: defaultdict(set)
        )
        reached: defaultdict[str, set[Point]] = defaultdict(set)
        for trace in self.art.findall(SVG + "g[@data-connection]"):
            for a, b in trace_lines(trace):
                edges[trace.attrib["data-net"]][a].add(b)

        def lands(net: str, name: str) -> list[Pad]:
            ref, number = name.split(".")
            pads = [p for p in self.footprints[ref].pads if p.number == number]
            assert pads and all(p.net == net for p in pads), (name, net)
            return pads

        def reaches(net: str, source: str, destinations: str) -> None:
            # Copper may end anywhere inside a land, not just at its centre.
            start = lands(net, source)
            graph = edges[net]
            pending = [
                xy for xy in graph if any(p.edge_distance(xy) <= 1e-6 for p in start)
            ]
            visited = set()
            while pending:
                xy = pending.pop()
                if xy not in visited:
                    visited.add(xy)
                    pending.extend(graph.get(xy, ()))
            reached[net].update(visited)
            for destination in destinations.split():
                end = lands(net, destination)
                assert any(
                    p.edge_distance(xy) <= 1e-6 for xy in visited for p in end
                ), (net, source, destination)

        # Keep these schematic expectations independent of the viewer's pin map.
        for net, source, receivers in (
            ("RESET_SINK", "U2.2", "R3.1"),
            ("ESP_EN", "SW1.1", "U3.3"),
            ("ESP_EN", "R3.2", "U3.3 TP3.1"),
            ("ESP_EN", "Q1.3", "U3.3 U7.1"),
            ("ESP_RX", "U4.21", "U3.34"),
            ("ESP_TX_SRC", "U3.35", "R5.1"),
            ("ESP_TX", "R5.2", "U4.20"),
            ("TMC_TX", "U3.28", "R34.1"),
            ("TMC_BUS", "R34.2", "U9.14 U10.14 U3.27"),
            ("ACTUATOR_ARM", "U3.12", "U7.2 R23.1"),
            ("ACT_OE_N", "U7.4", "U6.1 U8.1 R25.2 TP10.1"),
            ("DRV_DISABLE_CMD", "U3.16", "U8.2 R24.2"),
            ("DRIVERS_DISABLE", "U8.4", "U9.2 U10.2 R35.2 TP14.1"),
            ("BOOT_N", "Q2.3", "U3.25 R10.2 TP5.1"),
            ("BOOT_BASE", "R8.2", "Q2.1"),
            ("EN_BASE", "R7.2", "Q1.1"),
            ("USB_DM_CONN", "J1.A7", "U4.4"),
            ("USB_DM_CONN", "J1.B7", "U4.4"),
            ("USB_DP_CONN", "J1.B6", "U4.3"),
            ("USB_DTR_N", "U4.23", "Q2.2 R7.1 R9.2"),
            ("USB_RTS_N", "U4.19", "Q1.2 R8.1 R6.2"),
            ("USB_VBUS", "J1.A4", "U5.5 C16.1 R14.1"),
            ("USB_VBUS_SENSE", "R14.2", "R12.1 U4.8"),
            ("USB_BRIDGE_RESET_N", "R13.2", "U4.9"),
            ("USB_CC1", "J1.A5", "R16.1"),
            ("USB_CC2", "J1.B5", "R15.1"),
            ("VIN_RAW", "J3.1", "F1.1"),
            ("VIN_FUSED", "F1.2", "Q5.5 Q5.8"),
            ("REV_GATE", "R30.1", "Q5.4 D6.2"),
            ("BUCK_SW", "U1.2", "C1.2 L1.1"),
            ("BUCK_BST", "C1.1", "U1.6"),
            ("Net-(U1-FB)", "R2.2", "C2.2 U1.4 R1.1"),
            ("SOL_CMD", "U3.8", "U6.2"),
            ("SOL_SAFE", "U6.4", "R19.1"),
            ("SOL_ENABLE", "R19.2", "Q3.1 R17.1 TP7.1"),
            ("SOL_GATE_SINK", "Q3.3", "R21.1"),
            ("SOL_GATE", "R21.2", "Q4.4 R22.2"),
            ("SOL_POS", "Q4.8", "J2.1 D2.1"),
            # The indicator leaves a different point on the same diode pad.
            ("SOL_POS", "D2.1", "R18.1"),
            ("STATUS_ALARM", "U3.31", "R26.1 R27.1"),
            ("STATUS_IDLE", "U3.30", "R28.1 R29.1"),
            ("POWER_LED_A", "R11.2", "D1.2"),
            ("SOL_OUT_LED_A", "R18.2", "D3.2"),
            ("ALARM_LED_A", "R27.2", "D4.2"),
            ("IDLE_LED_A", "R29.2", "D5.2"),
            ("V12", "Q5.3", "Q5.1 D6.1"),
            ("V3V3", "L1.2", "R2.1 C3.1 C4.1 C2.1"),
            ("GND", "R1.2", "U1.1"),
            ("GND", "C25.2", "U9.10 U9.29"),
            ("GND", "C32.2", "U10.10 U10.29"),
        ):
            reaches(net, source, receivers)
        for axis, driver, connector, step, direction, cap, pump, vcp, sense in (
            ("X", "U9", "J4", "10", "11", 25, 27, 28, 32),
            ("Y", "U10", "J5", "33", "36", 32, 34, 35, 37),
        ):
            reaches(axis + "_STEP", "U3." + step, driver + ".16")
            reaches(axis + "_DIR", "U3." + direction, driver + ".19")
            reaches(axis + "_5VOUT", driver + ".8", f"C{cap}.1")
            reaches(axis + "_CPO", driver + ".4", f"C{pump}.1")
            reaches(axis + "_CPI", f"C{pump}.2", driver + ".5")
            reaches(axis + "_VCP", driver + ".6", f"C{vcp}.1")
            reaches(axis + "_SENSE_A", driver + ".23", f"R{sense}.1")
            reaches(axis + "_SENSE_B", driver + ".27", f"R{sense + 1}.1")
            for pin, (coil, output) in enumerate(
                (("A1", 24), ("A2", 21), ("B1", 26), ("B2", 1)), 1
            ):
                reaches(f"{axis}_{coil}", f"{driver}.{output}", f"{connector}.{pin}")

        # A reversed spur can leave the main path intact. Check every segment
        # back to a known source, including local feeds from the inner planes.
        vias = defaultdict(set)
        for via in self.art.findall(SVG + 'circle[@class="via"]'):
            vias[via.attrib["data-net"]].add(via_center(via))
        for net, graph in edges.items():
            ends = set().union(*graph.values())
            if net == "GND":
                # Ground returns end at a via or a driver's exposed pad.
                pads = lands(net, "U9.29") + lands(net, "U10.29")
                for xy in ends - graph.keys() - vias[net]:
                    assert any(p.edge_distance(xy) <= 1e-6 for p in pads), xy
            elif net in {"V12", "V3V3"}:
                assert graph.keys() - ends - vias[net] <= reached[net], net
            else:
                assert graph.keys() <= reached[net], (net, graph.keys() - reached[net])

    def test_pulses_meet_at_shared_pads_vias_and_forks(self) -> None:
        phases: dict[tuple[str, Point], float] = {}
        for trace in self.art.findall(SVG + "g[@data-connection]"):
            net = trace.attrib["data-net"]
            phase = float(trace.attrib["data-offset"])
            for a, b in trace_lines(trace):
                length = dist(a, b)
                for point, time in ((a, phase), (b, phase + length)):
                    expected = phases.setdefault((net, point), time)
                    # The standalone SVG rounds coordinates to four decimals.
                    assert time == pytest.approx(expected, abs=0.001), (net, point)
                phase += length

    def test_ground_vias_receive_returns(self) -> None:
        for trace in self.runs("GND"):
            for key in trace.attrib["data-ends"].split():
                if key.startswith("via-"):
                    _, end = list(trace_lines(trace))[-1]
                    assert end == via_center(self.by_id[key])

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
