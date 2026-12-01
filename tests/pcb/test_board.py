"""Geometry regressions for footprint placement and USB-C routing."""

import heapq
import json
import math
import re
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
from sexpdata import Symbol

from pcb.tools.board_data import (
    pad_center,
    pad_drill_hit,
    read_drill,
    write_via_fill_layer,
)
from pcb.tools.kicad_board import Board, Footprint, Point, children, read_kicad, values

USB_C_CONTACTS = (
    ("USB_DP_CONN", "A6", "B6"),
    ("USB_DM_CONN", "A7", "B7"),
)

INTERLOCK_SIGNALS = (
    "ESP_EN",
    "RESET_SINK",
    "ACTUATOR_ARM",
    "ACT_OE_N",
    "DRV_DISABLE_CMD",
    "DRIVERS_DISABLE",
    "SOL_CMD",
    "SOL_SAFE",
    "SOL_ENABLE",
)

# Follow supply and winding currents through the load and its bypass network.
# Every other net routed on L4 takes L3 ground as its reference.
L4_POWER_AND_WINDING_NETS = {
    "GND",
    "V3V3",
    "VIN_FUSED",
    "VIN_RAW",
    "X_A1",
    "X_A2",
    "X_B1",
    "X_B2",
    "Y_A1",
    "Y_A2",
    "Y_B1",
    "Y_B2",
}


def shortest_45_length(start, end):
    """Shortest horizontal, vertical and 45-degree path between two points."""
    diagonal, major = sorted(abs(a - b) for a, b in zip(start, end, strict=True))
    return major - diagonal + math.sqrt(2) * diagonal


def segment_ends(segment):
    return tuple(values(segment, "start")), tuple(values(segment, "end"))


def planar_trace_length(segments, start, end, vias=()):
    """Return the shortest planar trace length in millimetres."""
    edges = defaultdict(list)

    def connect(a, b, length):
        edges[a].append((b, length))
        edges[b].append((a, length))

    for segment in segments:
        (layer,) = values(segment, "layer")
        a, b = segment_ends(segment)
        connect((layer, a), (layer, b), math.dist(a, b))

    # The planar length excludes via barrels.
    copper = ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")
    for via in vias:
        at = tuple(values(via, "at"))
        first, last = sorted(copper.index(layer) for layer in values(via, "layers"))
        for top, bottom in pairwise(copper[first : last + 1]):
            connect((top, at), (bottom, at), 0)

    pending = [(0, start)]
    visited = set()
    while pending:
        distance, node = heapq.heappop(pending)
        if node == end:
            return distance
        if node in visited:
            continue
        visited.add(node)
        for neighbour, length in edges[node]:
            if neighbour not in visited:
                heapq.heappush(pending, (distance + length, neighbour))
    return math.inf


def overlapping_track_pitch(first, second):
    """Measure the center-to-center spacing where two parallel tracks overlap."""
    (ax, ay), (bx, by) = segment_ends(first)
    (cx, cy), (dx, dy) = segment_ends(second)
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    if abs(ux * (dy - cy) - uy * (dx - cx)) > 1e-5:
        return math.inf
    start, end = sorted(
        ((cx - ax) * ux + (cy - ay) * uy, (dx - ax) * ux + (dy - ay) * uy)
    )
    if min(length, end) <= max(0, start):
        return math.inf
    return abs(ux * (cy - ay) - uy * (cx - ax))


class CopperRegion:
    def __init__(self, vertices):
        self.first_vertex = tuple(vertices[0][1:])
        # A horizontal ray can only cross edges in its own 1 mm band.
        self.edges_by_y = defaultdict(list)
        _, ax, ay = vertices[-1]
        for _, bx, by in vertices:
            if ay != by:
                low, high = sorted((ay, by))
                for band in range(math.floor(low), math.ceil(high)):
                    self.edges_by_y[band].append((ax, ay, bx, by))
            ax, ay = bx, by

    def __contains__(self, point):
        x, y = point
        inside = False
        for ax, ay, bx, by in self.edges_by_y.get(math.floor(y), ()):
            if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
                inside = not inside
        return inside


def plane_fills(board, net):
    fills = defaultdict(list)
    for zone in children(board.tree, "zone"):
        if values(zone, "net", []) == [net]:
            for polygon in children(zone, "filled_polygon"):
                (layer,) = values(polygon, "layer")
                fills[layer].append(CopperRegion(values(polygon, "pts")))
    return fills


def in_fill(point, regions):
    return any(point in region for region in regions)


def rim_samples(center, size):
    """Sample the whole pad or via perimeter in one-degree increments."""
    x, y = center
    width, height = size
    for degree in range(360):
        angle = math.radians(degree)
        yield x + width / 2 * math.cos(angle), y + height / 2 * math.sin(angle)


def copper_strip_samples(start, end, width):
    """Sample the centerline and both copper edges every 0.02 mm or less."""
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    count = math.ceil(length / 0.02)
    half_width = width / 2
    for i in range(count):
        along = (i + 0.5) / count
        x, y = ax + along * dx, ay + along * dy
        for offset in (-half_width, 0, half_width):
            yield x - offset * dy / length, y + offset * dx / length


def track_samples(segment, *, margin=0):
    width = values(segment, "width")[0] + 2 * margin
    return copper_strip_samples(*segment_ends(segment), width)


def samples_outside_antipads(tracks, antipads):
    for track in tracks:
        for point in track_samples(track):
            if all(math.dist(point, at) > radius for at, radius in antipads):
                yield point


def via_plane_clearance_radius(via, reference):
    hole_clearance = values(via, "drill")[0] / 2 + 0.30
    outer_lands_only = str(values(via, "start_end_only", ["no"])[0]) == "yes"
    if outer_lands_only and reference not in values(via, "zone_layer_connections", []):
        return hole_clearance
    return max(values(via, "size")[0] / 2 + 0.20, hole_clearance)


def test_read_kicad_preserves_bare_symbols(tmp_path):
    source = tmp_path / "symbols.sexp"
    source.write_text('(root (t 1) (nil "label"))', encoding="utf-8")
    tree = read_kicad(source)
    assert values(tree, "t") == [1]
    assert values(tree, "nil") == ["label"]


def test_blind_via_only_connects_layers_in_its_span():
    at = (1, 2)
    via = [Symbol("via"), [Symbol("at"), *at], [Symbol("layers"), "F.Cu", "In1.Cu"]]
    assert planar_trace_length([], ("F.Cu", at), ("In1.Cu", at), [via]) == 0
    assert planar_trace_length([], ("F.Cu", at), ("In2.Cu", at), [via]) == math.inf


def test_fill_layer_uses_the_drill_diameter_at_each_flash(tmp_path):
    # Synthetic locations exercise aperture selection for two drill diameters.
    holes = [("U1", "1", 115.0, -69.0, 0.32), ("U2", "2", 162.9, -63.25, 0.30)]
    path = tmp_path / "sk.gbr"
    write_via_fill_layer(path, holes)
    records = path.read_text(encoding="utf-8").splitlines()
    assert "%TF.FileFunction,Viafill*%" in records
    assert [r for r in records if r.startswith(("%ADD", "D", "X"))] == [
        "%ADD10C,0.300*%",
        "%ADD11C,0.320*%",
        "D10*",
        "X162900000Y-63250000D03*",
        "D11*",
        "X115000000Y-69000000D03*",
    ]


@pytest.mark.slow  # Parses the full board and checks routed geometry.
class TestPlacementGeometry:
    board: Board
    project: dict
    footprints: dict[str, Footprint]
    vias: dict[Point, list]
    ground_fills: dict[str, list[CopperRegion]]
    segments: dict[tuple[str, str], list[list]]

    @classmethod
    def setup_class(cls):
        pcb = (
            Path(__file__).resolve().parents[2]
            / "pcb"
            / "kicad"
            / "PCW-MC-01.kicad_pcb"
        )
        cls.board = Board(pcb)
        cls.project = json.loads(
            pcb.with_suffix(".kicad_pro").read_text(encoding="utf-8")
        )
        cls.footprints = {f.ref: f for f in cls.board.footprints}
        cls.vias = {tuple(values(v, "at")): v for v in children(cls.board.tree, "via")}
        cls.ground_fills = plane_fills(cls.board, "GND")
        cls.segments = defaultdict(list)
        for segment in children(cls.board.tree, "segment"):
            (layer,) = values(segment, "layer")
            (net,) = values(segment, "net")
            cls.segments[layer, net].append(segment)

    def through_via_positions(self, net):
        return {
            at
            for at, via in self.vias.items()
            if values(via, "net") == [net] and values(via, "layers") == ["F.Cu", "B.Cu"]
        }

    def pad_xy(self, ref, pin):
        return pad_center(self.footprints[ref], pin)

    def top_trace_length(self, net, start, end, *, segments=None):
        if segments is None:
            segments = self.segments["F.Cu", net]
        return planar_trace_length(segments, ("F.Cu", start), ("F.Cu", end))

    def assert_straight_top_trace(self, net, start, end):
        length = self.top_trace_length(net, start, end)
        assert length == pytest.approx(math.dist(start, end), abs=5e-08), (
            net,
            start,
            end,
        )

    def multilayer_trace_length(self, net, start, end):
        segments = (
            s for s in children(self.board.tree, "segment") if values(s, "net") == [net]
        )
        vias = (
            v for v in children(self.board.tree, "via") if values(v, "net") == [net]
        )
        return planar_trace_length(segments, start, end, vias)

    def top_trace_contact(self, ref, pin):
        """Use the pad centre when routed, otherwise use its copper landing."""
        (pad,) = [p for p in self.footprints[ref].pads if p.number == pin]
        contacts = set()
        for track in self.segments["F.Cu", pad.net]:
            for key in ("start", "end"):
                at = tuple(values(track, key))
                distance = pad.edge_distance(at)
                if distance <= 0:
                    assert distance + values(track, "width")[0] / 2 <= 1e-06, (
                        ref,
                        pin,
                        at,
                    )
                    contacts.add(at)
        if pad.xy in contacts:
            return pad.xy
        assert len(contacts) == 1, (ref, pin, contacts)
        return contacts.pop()

    def l4_ground_referenced_nets(self):
        return sorted(
            net
            for (layer, net), tracks in self.segments.items()
            if layer == "B.Cu" and tracks and net not in L4_POWER_AND_WINDING_NETS
        )

    def test_routed_copper_uses_45_degree_increments(self):
        assert not children(self.board.tree, "arc"), "Found a curved copper track"
        for (layer, net), tracks in self.segments.items():
            directions = defaultdict(list)
            for track in tracks:
                start, end = segment_ends(track)
                # Compare exact offsets at KiCad's native nanometre resolution.
                dx, dy = (
                    round(b * 1_000_000) - round(a * 1_000_000)
                    for a, b in zip(start, end, strict=True)
                )
                detail = (layer, net, start, end)
                assert (dx, dy) != (0, 0), detail
                assert dx == 0 or dy == 0 or abs(dx) == abs(dy), detail
                directions[start].append((dx, dy))
                directions[end].append((-dx, -dy))

            terminals = {
                p.xy
                for f in self.footprints.values()
                for p in f.pads
                if p.net == net and p.on_layer(layer)
            }
            terminals.update(
                at for at, via in self.vias.items() if values(via, "net") == [net]
            )
            for point, vectors in directions.items():
                if len(vectors) == 2 and point not in terminals:
                    (ax, ay), (bx, by) = vectors
                    # Outward vectors meet at 135 or 180 degrees at a free bend.
                    assert ax * bx + ay * by < 0, (layer, net, point)

    def test_rotated_pin_one_and_slot_angle(self):
        usb = self.footprints["J2"]
        assert pad_center(usb, "B8") == (161.995, 64.75)
        shell = [pad for pad in usb.pads if pad.drill == (0.6, 1.7)]
        assert len(shell) == 2
        assert all(pad.angle % 180 == 90 for pad in shell)
        assert self.pad_xy("U4", "1") == (151.15, 60.97)

    def test_rotated_slot_matches_kicad_drill_export(self, tmp_path):
        # KiCad 10.0.8 export of J2's 0.6 × 1.7 mm slot rotated to 37 degrees.
        pad = next(p for p in self.footprints["J2"].pads if p.xy == (162.91, 67.32))
        expected = pad_drill_hit(replace(pad, angle=37))
        drill = tmp_path / "test-PTH.drl"
        drill.write_text(
            "METRIC\nT1C0.600\nG90\nT1\n"
            "X162.579Y-66.881G85X163.241Y-67.759\n"
            "X163.241Y-67.759G85X162.579Y-66.881\n"
            "X162.579Y-67.759G85X163.241Y-66.881\n",
            encoding="ascii",
        )
        forward, reverse, mirrored = read_drill(drill)
        assert forward == reverse == expected
        assert mirrored != expected

    def test_board_pads_are_horizontal_or_vertical(self):
        for footprint in self.board.footprints:
            for pad in footprint.pads:
                assert math.remainder(pad.angle, 90) == pytest.approx(0, abs=5e-08), (
                    footprint.ref,
                    pad.number,
                )

    def test_fitted_chip_resistors_and_capacitors_are_at_least_0402(self, subtests):
        for part in self.board.footprints:
            if "smd" not in part.attributes or part.attributes & {"dnp", "board_only"}:
                continue
            if not re.fullmatch(r"[RC]\d+", part.ref):
                continue
            with subtests.test(ref=part.ref, footprint=part.land):
                # KiCad's metric suffix gives nominal body dimensions in tenths of a millimetre.
                size = re.search(r"_(\d{2})(\d{2})Metric(?:_|$)", part.land)
                assert size is not None, (
                    "Expected metric body dimensions for this chip footprint"
                )
                width, length = sorted(map(int, size.groups()))
                assert width >= 5
                assert length >= 10

    def test_duplicate_switch_pads(self):
        switch = self.footprints["SW1"]
        assert switch.xy == (115.45, 53.2)
        assert math.dist(pad_center(switch, "1"), (115.45, 55.1)) == pytest.approx(
            0, abs=5e-08
        )

    def test_rear_recovery_probes(self):
        io, ground = (self.footprints[ref].pads[0] for ref in ("TP1", "TP2"))
        assert math.dist(io.xy, ground.xy) == pytest.approx(2.5, abs=5e-08)
        for probe, net, label in ((io, "BOOT_N", "IO0"), (ground, "GND", "GND")):
            assert probe.net == net
            assert probe.on_layer("B.Cu")
            assert not probe.on_layer("F.Cu")
            legends = [
                values(t, "at")[:2]
                for t in children(self.board.tree, "gr_text")
                if t[1] == label and values(t, "layer") == ["B.SilkS"]
            ]
            assert any(math.dist(probe.xy, pos) < 3 for pos in legends), label
        # Probe the centre and perimeter of the exposed circular IO0 land.
        assert in_fill(io.xy, self.ground_fills["In2.Cu"])
        for edge in rim_samples(io.xy, io.size):
            assert in_fill(edge, self.ground_fills["In2.Cu"]), edge

    def test_boot_crossover_runs_straight_between_its_two_vias(self):
        net = "BOOT_N"
        vias = self.through_via_positions(net)
        crossovers = []
        for track in self.segments["B.Cu", net]:
            start, end = segment_ends(track)
            if start in vias and end in vias:
                crossovers.append((start, end))
        assert len(crossovers) == 1
        upper, lower = sorted(crossovers[0], key=lambda point: point[1])
        assert upper[0] == lower[0]
        for landing, ref, pin in ((upper, "Q4", "3"), (lower, "U2", "25")):
            self.assert_straight_top_trace(net, landing, self.pad_xy(ref, pin))

    def test_boot_pullup_runs_straight_from_u2_through_the_recovery_via(self):
        gpio = self.pad_xy("U2", "25")
        pullup = self.pad_xy("R4", "2")
        probe = self.footprints["TP1"].pads[0]
        through_vias = self.through_via_positions("BOOT_N")
        (via,) = (
            at
            for ends in map(segment_ends, self.segments["B.Cu", "BOOT_N"])
            if any(probe.edge_distance(end) <= 0 for end in ends)
            for at in ends
            if at in through_vias
        )
        assert gpio[0] == via[0] == pullup[0]
        assert gpio[1] < via[1] < pullup[1]
        for pad in (gpio, pullup):
            self.assert_straight_top_trace("BOOT_N", pad, via)

    def test_boot_pullup_supply_via_lands_fully_in_l3_power(self):
        net = "V3V3"
        pad = self.pad_xy("R4", "1")
        feeds = self.through_via_positions(net)
        (via,) = (
            end
            for ends in map(segment_ends, self.segments["F.Cu", net])
            if pad in ends
            for end in ends
            if end in feeds
        )
        (supply,) = plane_fills(self.board, net)["In2.Cu"]
        diameter = values(self.vias[via], "size")[0]
        # A via straddling the plane edge can pass a centre-only check.
        for rim in rim_samples(via, (diameter, diameter)):
            assert rim in supply, rim

    def test_input_fuse_has_direct_top_layer_power_paths(self, subtests):
        for net, start, end, limit in (
            ("VIN_RAW", ("J1", "1"), ("F1", "1"), 6.3),
            ("VIN_FUSED", ("F1", "2"), ("Q1", "5"), 2.8),
        ):
            with subtests.test(net=net):
                assert not self.through_via_positions(net)
                assert (
                    self.top_trace_length(net, self.pad_xy(*start), self.pad_xy(*end))
                    <= limit
                )

    def test_reverse_polarity_gate_clamp_reaches_both_mosfet_pins_on_top(
        self, subtests
    ):
        for net, diode_pin, mosfet_pin in (("V12", "1", "2"), ("REV_GATE", "2", "4")):
            with subtests.test(net=net):
                diode = self.pad_xy("D1", diode_pin)
                mosfet = self.pad_xy("Q1", mosfet_pin)
                assert self.top_trace_length(net, diode, mosfet) < 3.0

    def test_routed_vias_clear_smt_pads(self):
        # Same-net pad and via overlap can pass KiCad's copper clearance DRC.
        smt = [
            (footprint.ref, pad)
            for footprint in self.board.footprints
            for pad in footprint.pads
            if pad.kind == "smd" and (pad.on_layer("F.Cu") or pad.on_layer("B.Cu"))
        ]
        # Measure from the copper edge. U1's larger mask opening is checked separately.
        for at, via in self.vias.items():
            (drill,) = values(via, "drill")
            distance, ref, number = min(
                (pad.edge_distance(at), ref, pad.number) for ref, pad in smt
            )
            gap = distance - drill / 2
            (size,) = values(via, "size")
            assert distance - size / 2 > 1e-06, (
                f"Via land at {at} touches SMT pad {ref}.{number}"
            )
            minimum = (
                0.20
                if values(via, "net")[0] in {"USB_DP_CONN", "USB_DM_CONN"}
                else 0.125
            )
            assert gap + 1e-06 >= minimum, (
                f"Via drill at {at} too close to SMT pad {ref}.{number}"
            )
            for pad in self.footprints["F1"].pads:
                assert pad.edge_distance(at) - drill / 2 >= 0.25, (
                    f"Via at {at} too close to F1.{pad.number}"
                )

    def test_via_lands_clear_pads_on_other_nets(self):
        clearance = self.project["board"]["design_settings"]["rules"]["min_clearance"]
        pads = [
            (f.ref, pad)
            for f in self.board.footprints
            for pad in f.pads
            if pad.kind in ("smd", "thru_hole")
            and (pad.on_layer("F.Cu") or pad.on_layer("B.Cu"))
        ]
        for at, via in self.vias.items():
            (net,) = values(via, "net")
            (diameter,) = values(via, "size")
            gap, ref, pin = min(
                (pad.edge_distance(at) - diameter / 2, ref, pad.number)
                for ref, pad in pads
                if pad.net != net
            )
            assert gap + 1e-06 >= clearance, f"{net} via at {at} to {ref}.{pin}"

    def test_cp2102n_self_powered_circuit(self):
        def nets(ref):
            return {p.number: p.net for p in self.footprints[ref].pads if p.number}

        bridge = nets("U4")
        assert self.footprints["U4"].fields["MPN"] == "CP2102N-A02-GQFN24R"
        for pin in ("5", "6", "7"):
            assert bridge[pin] == "V3V3"
        for pin in ("2", "25"):
            assert bridge[pin] == "GND"
        assert (bridge["19"], bridge["20"], bridge["21"], bridge["23"]) == (
            "USB_RTS_N",
            "ESP_TX",
            "ESP_RX",
            "USB_DTR_N",
        )
        assert self.footprints["U3"].fields["MPN"] == "TPD4E05U06DQAR"
        clamp = nets("U3")
        assert {
            pin: net
            for (pin, net) in clamp.items()
            if not net.startswith("unconnected-")
        } == {
            "1": bridge["4"],
            "2": bridge["3"],
            "3": "GND",
            "5": "USB_VBUS",
            "8": "GND",
            "9": bridge["3"],
            "10": bridge["4"],
        }
        assert {
            pin for (pin, net) in clamp.items() if net.startswith("unconnected-")
        } == {"4", "6", "7"}
        assert (bridge["3"], bridge["4"]) == ("USB_DP_CONN", "USB_DM_CONN")
        for ref, value, net1, net2 in (
            ("R29", "22.1k", "USB_VBUS", bridge["8"]),
            ("R30", "47.5k", bridge["8"], "GND"),
            ("R47", "1k", "V3V3", bridge["9"]),
        ):
            assert self.footprints[ref].fields["Value"] == value
            assert nets(ref) == {"1": net1, "2": net2}
        for ref in ("C10", "C11", "C29", "C36", "C37", "C38"):
            assert nets(ref) == {"1": "V3V3", "2": "GND"}
            expected = "100n / 16V" if ref in {"C10", "C11", "C29"} else "4.7u / 16V"
            assert self.footprints[ref].fields["Value"] == expected

    def test_usb_vbus_divider_has_short_top_layer_connections(self, subtests):
        for net, start, end, limit in (
            ("USB_VBUS", ("J2", "B4"), ("R29", "1"), 5.0),
            ("USB_VBUS_SENSE", ("R29", "2"), ("U4", "8"), 2.2),
        ):
            with subtests.test(net=net):
                a, b = (self.pad_xy(ref, pin) for ref, pin in (start, end))
                assert self.top_trace_length(net, a, b) < limit

    def test_usb_c_duplicate_contact_ties(self):
        connector = self.footprints["J2"]
        plus, minus = "USB_DP_CONN", "USB_DM_CONN"
        a6, b6, a7, b7 = (
            pad_center(connector, pin) for pin in ("A6", "B6", "A7", "B7")
        )
        pad = next(p for p in connector.pads if p.number == "A7")
        row_x, row_y = pad.xy

        assert not self.through_via_positions(plus)
        assert not self.segments["B.Cu", plus]
        right = [
            s
            for s in self.segments["F.Cu", plus]
            if min(values(s, "start")[0], values(s, "end")[0]) >= row_x
        ]
        length = self.top_trace_length(plus, a6, b6, segments=right)
        assert length <= 3.5
        (crossing,) = [
            s
            for s in right
            if min(values(s, "start")[1], values(s, "end")[1])
            < row_y
            < max(values(s, "start")[1], values(s, "end")[1])
        ]
        x, _ = values(crossing, "start")
        assert x == values(crossing, "end")[0]
        assert pad.edge_distance((x, row_y)) > 0
        assert values(crossing, "width") == [0.39]

        vias = self.through_via_positions(minus)
        assert len(vias) == 2
        for x, _ in vias:
            assert x < row_x
            assert pad.edge_distance((x, row_y)) > 0
        assert math.isinf(self.top_trace_length(minus, a7, b7))
        tie = self.multilayer_trace_length(minus, ("F.Cu", a7), ("F.Cu", b7))
        assert round(tie, 2) <= 4.15
        upper, lower = sorted(vias, key=lambda xy: xy[1])
        bottom = self.segments["B.Cu", minus]
        assert len(bottom) == 2
        for segment in bottom:
            assert values(segment, "width") == [0.364]
        crossing_length = planar_trace_length(bottom, ("B.Cu", upper), ("B.Cu", lower))
        assert crossing_length == pytest.approx(
            shortest_45_length(upper, lower), abs=5e-08
        )
        assert crossing_length <= 1.5

        # A7 reaches its via by branching perpendicularly off the straight pair.
        tap = (upper[0], row_y)
        branch = self.top_trace_length(minus, tap, upper)
        assert branch == pytest.approx(row_y - upper[1], abs=5e-08)
        lead = self.top_trace_length(minus, b7, lower)
        assert lead == pytest.approx(shortest_45_length(b7, lower), abs=5e-08)

    def test_usb_cc_contacts_reach_their_pulldowns_with_at_most_one_exposed_bend(
        self, subtests
    ):
        for net, contact, resistor in (
            ("USB_CC1", "A5", "R12"),
            ("USB_CC2", "B5", "R13"),
        ):
            with subtests.test(net=net):
                pads = [
                    next(p for p in self.footprints[ref].pads if p.number == number)
                    for ref, number in (("J2", contact), (resistor, "1"))
                ]
                start, end = (p.xy for p in pads)
                assert not self.through_via_positions(net)
                # A centring segment wholly inside an SMT land adds no exposed bend.
                exposed = [
                    s
                    for s in self.segments["F.Cu", net]
                    if not any(
                        all(
                            p.edge_distance(values(s, k)) <= 0 for k in ("start", "end")
                        )
                        for p in pads
                    )
                ]
                assert len(exposed) <= 2
                length = self.top_trace_length(net, start, end)
                assert length < 3.5
                assert length == pytest.approx(
                    shortest_45_length(start, end), abs=5e-08
                )

    def test_both_usb_vbus_contacts_reach_the_esd_clamp_on_top(self, subtests):
        net = "USB_VBUS"
        assert not self.through_via_positions(net)
        a9, a4 = (self.pad_xy("J2", pin) for pin in ("A9", "A4"))
        right = [
            s
            for s in self.segments["F.Cu", net]
            if min(values(s, "start")[0], values(s, "end")[0]) >= a9[0]
        ]
        assert len(right) <= 5
        assert self.top_trace_length(net, a9, a4, segments=right) < 7.8
        clamp = self.pad_xy("U3", "5")
        bypass = self.pad_xy("C12", "1")
        assert self.top_trace_length(net, clamp, bypass) < 1.5
        for pin, limit in (("A4", 4.8), ("A9", 12.8)):
            start = self.pad_xy("J2", pin)
            with subtests.test(pin=pin):
                assert self.top_trace_length(net, start, clamp) < limit

    def test_x_driver_shunt_paths_match_at_each_track_width(self):
        paths = []
        for net, pin, resistor in (
            ("X_SENSE_A", "23", "R17"),
            ("X_SENSE_B", "27", "R18"),
        ):
            by_width: dict[float, float] = defaultdict(float)
            for track in self.segments["F.Cu", net]:
                (width,) = values(track, "width")
                by_width[width] += math.dist(*segment_ends(track))
            start = self.pad_xy("U5", pin)
            end = self.pad_xy(resistor, "1")
            length = self.top_trace_length(net, start, end)
            assert length == pytest.approx(shortest_45_length(start, end), abs=5e-08)
            assert length == pytest.approx(sum(by_width.values()), abs=5e-08)
            paths.append(by_width)
        first, second = paths
        assert first.keys() == second.keys()
        for width in first:
            assert first[width] == pytest.approx(second[width], abs=0.01)

    def test_usb_dimensions_match_the_7628_design(self, subtests):
        (setup,) = children(self.board.tree, "setup")
        (stackup,) = children(setup, "stackup")
        layers = {layer[1]: layer for layer in children(stackup, "layer")}
        expected = {
            "F.Cu": 0.035,
            "In1.Cu": 0.0152,
            "In2.Cu": 0.0152,
            "B.Cu": 0.035,
            "dielectric 1": 0.2104,
            "dielectric 2": 1.065,
            "dielectric 3": 0.2104,
        }
        assert {
            name: values(layers[name], "thickness")[0] for name in expected
        } == expected
        for name in ("dielectric 1", "dielectric 3"):
            assert values(layers[name], "material") == ["FR4 (7628)"]
            assert values(layers[name], "epsilon_r") == [4.4]
        settings = self.project["net_settings"]
        usb = next(c for c in settings["classes"] if c["name"] == "USB data")
        width, gap = 0.28, 0.22
        assert (usb["diff_pair_width"], usb["diff_pair_gap"]) == (width, gap)
        assert usb["track_width"] == width
        plus, minus = "USB_DP_CONN", "USB_DM_CONN"
        for net in (plus, minus):
            assert "USB data" in settings["netclass_assignments"][net]
        # Sample the coupled straight runs from the bridge fanout through U3 to J2.
        for x in (154.1, 154.72, 157.55, 158.36, 159.6, 160.4, 161.1):
            with subtests.test(x=x):
                pair = []
                for net, pin in ((plus, "A6"), (minus, "A7")):
                    _, lane_y = self.pad_xy("J2", pin)
                    hits = []
                    for track in self.segments["F.Cu", net]:
                        (ax, ay), (bx, by) = segment_ends(track)
                        if ay == by == lane_y and min(ax, bx) < x < max(ax, bx):
                            hits.append(track)
                    assert len(hits) == 1, net
                    assert values(hits[0], "width") == [width]
                    pair.append(hits[0])
                assert overlapping_track_pitch(*pair) - width == pytest.approx(
                    gap, abs=5e-08
                )

    def test_usb_main_pair_runs_on_top_over_l2_from_j2_through_u3_to_u4(self, subtests):
        width = next(
            c["diff_pair_width"]
            for c in self.project["net_settings"]["classes"]
            if c["name"] == "USB data"
        )
        for net, contact, entry, clamp, bridge in (
            ("USB_DP_CONN", "A6", "9", "2", "3"),
            ("USB_DM_CONN", "A7", "10", "1", "4"),
        ):
            with subtests.test(net=net):
                start, pass_pad, active, end = (
                    self.pad_xy(ref, pin)
                    for ref, pin in (
                        ("J2", contact),
                        ("U3", entry),
                        ("U3", clamp),
                        ("U4", bridge),
                    )
                )
                # The A7 via branches off the straight pair. Its L2 opening
                # can overlap the trace, but its drill must clear the full width.
                openings = []
                if contact == "A7":
                    at = min(
                        self.through_via_positions(net),
                        key=lambda p: math.dist(p, start),
                    )
                    (drill,) = values(self.vias[at], "drill")
                    assert start[1] - at[1] > (width + drill) / 2
                    openings.append(
                        (at, via_plane_clearance_radius(self.vias[at], "In1.Cu") + 0.01)
                    )
                grounded = [
                    s
                    for s in self.segments["F.Cu", net]
                    if all(
                        in_fill(p, self.ground_fills["In1.Cu"])
                        for p in samples_outside_antipads([s], openings)
                    )
                ]
                distance = 0
                nodes = [start, pass_pad, active, end]
                for a, b in pairwise(nodes):
                    tracks = (
                        [s for s in grounded if values(s, "width") == [width]]
                        if a == start
                        else grounded
                    )
                    length = self.top_trace_length(net, a, b, segments=tracks)
                    if b != end:
                        assert length == pytest.approx(
                            shortest_45_length(a, b), abs=5e-08
                        )
                    else:
                        assert length < 7.2
                    distance += length
                assert distance == pytest.approx(
                    self.multilayer_trace_length(net, ("F.Cu", start), ("F.Cu", end)),
                    abs=5e-08,
                )
                assert all(
                    active[0] < pass_pad[0] < x and math.dist((x, y), start) < 2.0
                    for (x, y) in self.through_via_positions(net)
                )

    def test_usb_route_lengths_in_both_plug_orientations(self):
        lengths = defaultdict(list)
        (general,) = children(self.board.tree, "general")
        (thickness,) = values(general, "thickness")
        for net, a_pin, b_pin in USB_C_CONTACTS:
            bridge = next(p.xy for p in self.footprints["U4"].pads if p.net == net)
            for pin in (a_pin, b_pin):
                start = self.pad_xy("J2", pin)
                length = self.multilayer_trace_length(
                    net, ("F.Cu", start), ("F.Cu", bridge)
                )
                assert math.isfinite(length), (pin, net)
                top = self.top_trace_length(net, start, bridge)
                assert math.isfinite(top) == (pin != "B7")
                if pin == "B7":
                    length += 2 * thickness
                lengths[pin[0]].append(length)
        for orientation, (plus, minus) in lengths.items():
            assert abs(plus - minus) <= 1.27, orientation

    def test_usb_bridge_and_bypass_capacitors_have_local_ground_vias(self, subtests):
        ground = self.ground_fills["In1.Cu"]
        returns = [
            at for at in self.through_via_positions("GND") if in_fill(at, ground)
        ]
        for ref, limit in (
            ("U4", 1.15),
            ("C10", 0.8),
            ("C11", 1.8),
            ("C29", 0.8),
            ("C12", 0.9),
        ):
            start = self.pad_xy(ref, "2")
            with subtests.test(ref=ref):
                lengths = [
                    self.top_trace_length("GND", start, at)
                    for at in returns
                    if math.dist(start, at) < limit
                ]
                assert min(lengths, default=math.inf) < limit

    def test_usb_bridge_reset_branches(self, subtests):
        for net, bridge_pin, destinations in (
            ("USB_DTR_N", "23", (("R8", "2", 3.2), ("R5", "1", 6.5), ("Q4", "2", 4.5))),
            ("USB_RTS_N", "19", (("R7", "2", 9.0), ("R6", "1", 3.7), ("Q3", "2", 6.0))),
        ):
            start = self.pad_xy("U4", bridge_pin)
            assert not self.through_via_positions(net), net
            for ref, pin, limit in destinations:
                with subtests.test(net=net, ref=ref):
                    end = self.pad_xy(ref, pin)
                    assert self.top_trace_length(net, start, end) < limit

    def test_step_pulldowns_lie_on_the_route_to_each_driver(self, subtests):
        for net, gpio, resistor, driver in (
            ("X_STEP", "10", "R31", "U5"),
            ("Y_STEP", "33", "R32", "U6"),
        ):
            with subtests.test(net=net):
                source = self.pad_xy("U2", gpio)
                junction = self.pad_xy(resistor, "1")
                end = self.pad_xy(driver, "16")
                direct = self.multilayer_trace_length(
                    net, ("F.Cu", source), ("F.Cu", end)
                )
                assert math.isfinite(direct)
                to_junction = self.multilayer_trace_length(
                    net, ("F.Cu", source), ("F.Cu", junction)
                )
                to_driver = self.top_trace_length(net, junction, end)
                assert direct == pytest.approx(to_junction + to_driver, abs=5e-08)

    def test_drivers_align_with_their_motor_connectors(self):
        offsets = []
        for driver_ref, connector_ref in (("U5", "J3"), ("U6", "J4")):
            driver = self.footprints[driver_ref]
            connector = self.footprints[connector_ref]
            pin = pad_center(connector, "1")
            offsets.append(
                tuple(round(a - b, 6) for a, b in zip(driver.xy, pin, strict=True))
            )
        assert offsets[0] == offsets[1]
        assert self.footprints["U5"].angle == self.footprints["U6"].angle
        assert self.footprints["J3"].angle == self.footprints["J4"].angle

    def test_x_driver_charge_pump_traces_are_short_and_matched(self):
        lengths = []
        for net, pin, cap_pin in (("X_CPO", "4", "1"), ("X_CPI", "5", "2")):
            start = self.top_trace_contact("U5", pin)
            landing = self.top_trace_contact("C18", cap_pin)
            length = self.top_trace_length(net, start, landing)
            assert length == pytest.approx(
                shortest_45_length(start, landing), abs=5e-08
            )
            assert length < 2.3
            lengths.append(length)
        assert lengths[0] == pytest.approx(lengths[1], abs=5e-08)

    def test_motor_controls_turn_once_on_l4_and_step_continues_through_its_via(
        self, subtests
    ):
        for net in ("X_STEP", "X_DIR", "Y_STEP", "Y_DIR"):
            with subtests.test(net=net):
                vias = self.through_via_positions(net)
                assert len(vias) == 2
                source, driver = sorted(vias, key=lambda at: at[1])
                tracks = self.segments["B.Cu", net]
                assert len(tracks) == 2
                ends = [set(segment_ends(s)) for s in tracks]
                (corner,) = ends[0] & ends[1]
                assert ends[0] ^ ends[1] == vias
                assert corner[0] == source[0]
                assert corner[1] > source[1]
                assert driver[1] > corner[1]
                assert driver[0] - corner[0] == pytest.approx(
                    driver[1] - corner[1], abs=5e-08
                )
                if net.endswith("_STEP"):
                    resistor = "R31" if net == "X_STEP" else "R32"
                    pad = self.pad_xy(resistor, "1")
                    length = self.multilayer_trace_length(
                        net, ("B.Cu", corner), ("F.Cu", pad)
                    )
                    assert length == pytest.approx(math.dist(corner, pad), abs=5e-08)

    def test_status_lights_run_on_top_from_gpio_to_each_led_row(self, subtests):
        for net, pin, pull, series, led in (
            ("STATUS_IDLE", "30", "R26", "R24", "D7"),
            ("STATUS_ALARM", "31", "R27", "R25", "D8"),
        ):
            with subtests.test(net=net):
                assert not self.through_via_positions(net)
                gpio, tap, end = (
                    self.pad_xy(r, p)
                    for r, p in (("U2", pin), (pull, "1"), (series, "1"))
                )
                to_tap = self.top_trace_length(net, gpio, tap)
                total = self.top_trace_length(net, gpio, end)
                assert total < 9.5
                assert total == pytest.approx(to_tap + math.dist(tap, end), abs=5e-08)
                output = self.pad_xy(series, "2")
                anode = next(p for p in self.footprints[led].pads if p.number == "2")
                assert output[1] == anode.xy[1]
                assert self.top_trace_length(
                    anode.net, output, anode.xy
                ) == pytest.approx(math.dist(output, anode.xy), abs=5e-08)

    def test_bridge_uart_uses_one_bottom_run_between_two_short_top_fanouts(
        self, subtests
    ):
        for net, ref, pin, bridge_pin in (
            ("ESP_TX", "R28", "2", "20"),
            ("ESP_RX", "U2", "34", "21"),
        ):
            with subtests.test(net=net):
                vias = self.through_via_positions(net)
                assert len(vias) == 2
                left, right = sorted(vias)
                source = self.pad_xy(ref, pin)
                bridge = self.pad_xy("U4", bridge_pin)
                assert self.top_trace_length(net, source, left) < 1.6
                assert self.top_trace_length(net, right, bridge) < 2
                bottom = self.segments["B.Cu", net]
                assert len(bottom) == 2
                length = sum(math.dist(*segment_ends(t)) for t in bottom)
                assert length == pytest.approx(
                    shortest_45_length(left, right), abs=5e-08
                )
                assert self.multilayer_trace_length(
                    net, ("B.Cu", left), ("B.Cu", right)
                ) == pytest.approx(length, abs=5e-08)

    def test_solenoid_switch_polarity_and_default_off_paths(self, subtests):
        assignments = self.project["net_settings"]["netclass_assignments"]
        assert "Load2A" in assignments.get("SOL_POS", [])
        expected = {
            "Q6": {
                "1": "V12",
                "2": "V12",
                "3": "V12",
                "4": "SOL_GATE",
                "5": "SOL_POS",
                "6": "SOL_POS",
                "7": "SOL_POS",
                "8": "SOL_POS",
            },
            "Q7": {"1": "SOL_ENABLE", "2": "GND", "3": "SOL_GATE_SINK"},
            "R21": {"1": "SOL_SAFE", "2": "SOL_ENABLE"},
            "R22": {"1": "SOL_ENABLE", "2": "GND"},
            "R33": {"1": "V12", "2": "SOL_GATE"},
            "R45": {"1": "SOL_GATE_SINK", "2": "SOL_GATE"},
            "D4": {"1": "SOL_POS", "2": "GND"},
            "J5": {"1": "SOL_POS", "2": "GND"},
            "R23": {"1": "SOL_CMD", "2": "SOL_LED_A"},
            "D6": {"1": "GND", "2": "SOL_LED_A"},
            "R46": {"1": "SOL_POS", "2": "SOL_OUT_LED_A"},
            "D9": {"1": "GND", "2": "SOL_OUT_LED_A"},
        }
        for ref, pin_nets in expected.items():
            with subtests.test(ref=ref):
                actual = {
                    pad.number: pad.net
                    for pad in self.footprints[ref].pads
                    if pad.number
                }
                assert actual == pin_nets

    def test_solenoid_base_and_collector_have_short_direct_top_traces(self, subtests):
        for net, source, dest in (
            ("SOL_ENABLE", ("R21", "2"), ("R22", "1")),
            ("SOL_ENABLE", ("R22", "1"), ("Q7", "1")),
            ("SOL_ENABLE", ("R22", "1"), ("TP14", "1")),
            ("SOL_GATE_SINK", ("Q7", "3"), ("R45", "1")),
        ):
            with subtests.test(net=net, source=source, dest=dest):
                start = self.top_trace_contact(*source)
                end = self.top_trace_contact(*dest)
                length = self.top_trace_length(net, start, end)
                assert length < 2.0
                assert length == pytest.approx(math.dist(start, end), abs=5e-08)
                assert not self.through_via_positions(net)

    def test_solenoid_pull_down_bridges_q7_and_its_probe_pair(self):
        base = self.top_trace_contact("R22", "1")
        ground = self.top_trace_contact("R22", "2")
        emitter = self.top_trace_contact("Q7", "2")
        assert ground[1] == emitter[1]

        base_probe = self.pad_xy("TP14", "1")
        ground_probe = self.pad_xy("TP15", "1")
        assert base_probe[0] == base[0] == ground[0] == ground_probe[0]
        assert ground_probe[1] < ground[1] < base[1] < base_probe[1]
        assert base_probe[1] - ground_probe[1] == pytest.approx(5.08)
        for start, end in pairwise((emitter, ground, ground_probe)):
            assert self.top_trace_length("GND", start, end) == pytest.approx(
                math.dist(start, end)
            )

    def test_solenoid_gate_trace_passes_between_q6_pins_3_and_4(self):
        gate = self.top_trace_contact("Q6", "4")
        resistor = self.top_trace_contact("R45", "2")
        pullup = self.top_trace_contact("R33", "2")
        assert not self.through_via_positions("SOL_GATE")
        length = self.top_trace_length("SOL_GATE", resistor, gate)
        assert length < 7.0
        assert length == pytest.approx(shortest_45_length(resistor, gate))

        source = next(p for p in self.footprints["Q6"].pads if p.number == "3")
        left, _, right, _ = source.bounds(source.size)
        mid_y = (gate[1] + source.xy[1]) / 2
        across_gap = [
            s
            for s in self.segments["F.Cu", "SOL_GATE"]
            if all(y == pytest.approx(mid_y, abs=1e-6) for _, y in segment_ends(s))
        ]
        entry = min(at for segment in across_gap for at in segment_ends(segment))
        assert entry[0] < left
        assert pullup[0] > right
        crossing = self.top_trace_length("SOL_GATE", entry, pullup, segments=across_gap)
        assert crossing == pytest.approx(math.dist(entry, pullup))
        assert self.top_trace_length("SOL_GATE", resistor, pullup) == pytest.approx(
            self.top_trace_length("SOL_GATE", resistor, entry) + crossing
        )

    def test_solenoid_bypass_capacitors_share_a_short_12v_feed(self):
        source = self.pad_xy("Q6", "1")
        ceramic = self.pad_xy("C28", "1")
        bulk = self.pad_xy("C34", "1")
        length = self.top_trace_length("V12", source, bulk)
        assert length < 4.5
        assert length == pytest.approx(math.dist(source, bulk))
        assert length == pytest.approx(
            self.top_trace_length("V12", source, ceramic)
            + self.top_trace_length("V12", ceramic, bulk)
        )

    def test_solenoid_indicator_routing_and_silkscreen(self, subtests):
        output, ground = (self.pad_xy("J5", pin) for pin in ("1", "2"))
        feed, series = (self.pad_xy("R46", pin) for pin in ("1", "2"))
        cathode, anode = (self.pad_xy("D9", pin) for pin in ("1", "2"))
        # R46 and D9 form a column to the right of the two connector pins.
        assert feed[0] > output[0]
        assert output[1] == feed[1]
        assert series[0] == anode[0]
        assert cathode[1] == ground[1]
        for net, start, end in (
            ("SOL_POS", output, feed),
            ("SOL_OUT_LED_A", series, anode),
            ("GND", cathode, ground),
        ):
            with subtests.test(net=net, start=start, end=end):
                assert {start, end} in [
                    {tuple(values(s, "start")), tuple(values(s, "end"))}
                    for s in self.segments["F.Cu", net]
                ]
        (legend,) = (
            t
            for t in children(self.board.tree, "gr_text")
            if t[1] == "SOL" and values(t, "layer") == ["F.SilkS"]
        )
        x, y, _ = values(legend, "at")
        assert x > self.footprints["D9"].xy[0]
        assert y == self.footprints["D9"].xy[1]

    def test_single_channel_buffers_share_enable_and_have_local_bypasses(
        self, subtests
    ):
        for ref, command, output, bypass in (
            ("U9", "DRV_DISABLE_CMD", "DRIVERS_DISABLE", "C39"),
            ("U12", "SOL_CMD", "SOL_SAFE", "C31"),
        ):
            with subtests.test(ref=ref):
                chip = self.footprints[ref]
                assert chip.fields["MPN"] == "SN74LVC1G125DBVR"
                assert chip.fields["LCSC"] == "C23654"
                assert {p.number: p.net for p in chip.pads} == {
                    "1": "ACT_OE_N",
                    "2": command,
                    "3": "GND",
                    "4": output,
                    "5": "V3V3",
                }
                cap = self.footprints[bypass]
                assert cap.fields["MPN"] == "CL10B104KB8NNNC"
                assert {p.number: p.net for p in cap.pads} == {"1": "V3V3", "2": "GND"}
                assert (
                    self.top_trace_length(
                        "V3V3",
                        self.top_trace_contact(ref, "5"),
                        self.top_trace_contact(bypass, "1"),
                    )
                    < 2.0
                )

    def test_u10_and_u12_bypasses_have_short_direct_plane_connections(self, subtests):
        power_plane = plane_fills(self.board, "V3V3")["In2.Cu"]

        def via_row(net, pad, plane):
            candidates = [
                at
                for at in self.through_via_positions(net)
                if 0 < math.dist(at, pad) < 1.6
                and self.top_trace_length(net, pad, at)
                == pytest.approx(math.dist(pad, at), abs=5e-08)
            ]
            assert len(candidates) == 1, (net, pad, candidates)
            via = candidates[0]
            assert in_fill(via, plane)
            assert via[0] == pad[0]
            return via[1]

        for chip, cap in (("U10", "C32"), ("U12", "C31")):
            with subtests.test(chip=chip, cap=cap):
                vcc = self.top_trace_contact(chip, "5")
                supply = self.top_trace_contact(cap, "1")
                ground = self.top_trace_contact(cap, "2")
                assert supply[0] == vcc[0]
                self.assert_straight_top_trace("V3V3", vcc, supply)
                row = via_row("V3V3", supply, power_plane)
                assert row == via_row("GND", ground, self.ground_fills["In1.Cu"])
                assert supply[1] == ground[1]
                if chip == "U10":
                    assert vcc[1] < row < supply[1]
                else:
                    # C31's right-hand supply pad sits directly below U12 pin 5.
                    assert ground[0] < supply[0] == self.pad_xy(chip, "5")[0]
                    assert vcc[1] < supply[1] < row

    def test_r38_and_u12_share_a_straight_ground_return(self):
        resistor = self.top_trace_contact("R38", "2")
        buffer = self.top_trace_contact("U12", "3")
        assert resistor[0] == buffer[0]
        (via,) = (
            at
            for at in self.through_via_positions("GND")
            if at[0] == resistor[0] and resistor[1] < at[1] < buffer[1]
        )
        assert in_fill(via, self.ground_fills["In1.Cu"])
        for pad in (resistor, buffer):
            self.assert_straight_top_trace("GND", pad, via)

    def test_u9_ground_trace_reaches_its_via(self):
        pad = self.pad_xy("U9", "3")
        via = min(self.through_via_positions("GND"), key=lambda at: math.dist(pad, at))
        assert in_fill(via, self.ground_fills["In1.Cu"])
        assert pad[1] == via[1]
        assert self.top_trace_length("GND", pad, via) == pytest.approx(
            math.dist(pad, via), abs=5e-08
        )

    def test_reset_supervisor_runs_straight_through_r40_to_switch(self):
        resistor = self.footprints["R40"]
        reset = self.pad_xy("U11", "2")
        sink, en = (pad_center(resistor, pin) for pin in ("1", "2"))
        switch = max(
            (p for p in self.footprints["SW1"].pads if p.net == "ESP_EN"),
            key=lambda p: p.xy[0],
        )
        landing = (en[0], switch.xy[1])
        assert switch.edge_distance(landing) < -0.09
        copper = self.top_trace_length("RESET_SINK", reset, sink)
        copper += self.top_trace_length("ESP_EN", en, landing)
        # Equality includes the resistor axis, so a jog on either side also fails.
        assert copper + math.dist(sink, en) == pytest.approx(
            math.dist(reset, landing), abs=5e-08
        )
        assert copper < 3.2
        esp_en = self.pad_xy("U2", "3")
        assert self.top_trace_length("ESP_EN", landing, esp_en) < 8

    def test_interlock_signals_stay_on_top(self, subtests):
        for net in INTERLOCK_SIGNALS:
            with subtests.test(net=net):
                layers = {
                    layer
                    for (layer, name), tracks in self.segments.items()
                    if name == net and tracks
                }
                assert layers == {"F.Cu"}
                assert not self.through_via_positions(net)

    def test_buffer_command_routes_pass_through_their_bias_resistors(self, subtests):
        for net, gpio_pin, taps, buffer, limit in (
            ("DRV_DISABLE_CMD", "16", [("R37", "2")], "U9", 7.5),
            ("SOL_CMD", "8", [("R23", "1"), ("R38", "1")], "U12", 16.0),
        ):
            with subtests.test(net=net):
                pads = [("U2", gpio_pin), *taps, (buffer, "2")]
                points = [self.top_trace_contact(ref, pin) for ref, pin in pads]
                length = self.top_trace_length(net, points[0], points[-1])
                assert length < limit
                assert length == pytest.approx(
                    sum(
                        self.top_trace_length(net, a, b) for (a, b) in pairwise(points)
                    ),
                    abs=5e-08,
                )
                bias, input_pin = points[-2:]
                self.assert_straight_top_trace(net, bias, input_pin)
                assert bias[0] == input_pin[0]

    def test_solenoid_buffer_routes_to_r21_and_takes_enable_through_tp12(self):
        led_tap = self.pad_xy("R23", "1")
        command = self.top_trace_contact("U12", "2")
        assert self.top_trace_length("SOL_CMD", led_tap, command) == pytest.approx(
            shortest_45_length(led_tap, command), abs=5e-08
        )
        source = self.pad_xy("U12", "4")
        load = self.pad_xy("R21", "1")
        output_length = self.top_trace_length("SOL_SAFE", source, load)
        assert output_length < 2.0
        drive = self.pad_xy("R21", "2")
        base = self.pad_xy("Q7", "1")
        pull_down = self.top_trace_contact("R22", "1")
        assert source[1] == load[1] == drive[1] == pull_down[1] == base[1]
        assert source[0] > load[0] > drive[0] > pull_down[0] > base[0]
        assert output_length == pytest.approx(math.dist(source, load), abs=5e-08)
        gate, probe, enable = (
            self.top_trace_contact(ref, pin)
            for ref, pin in (("U10", "4"), ("TP12", "1"), ("U12", "1"))
        )
        assert shortest_45_length(gate, enable) == pytest.approx(
            sum(
                self.top_trace_length("ACT_OE_N", a, b)
                for a, b in pairwise((gate, probe, enable))
            ),
            abs=5e-08,
        )
        motor = self.pad_xy("U9", "1")
        pullup = self.pad_xy("R36", "2")
        assert self.top_trace_length("ACT_OE_N", gate, motor) == pytest.approx(
            sum(
                self.top_trace_length("ACT_OE_N", a, b)
                for a, b in pairwise((gate, pullup, motor))
            ),
            abs=5e-08,
        )

    def test_x_motor_routes_are_visible_beside_the_solenoid_buffer(self):
        pad_right = max(
            pad.bounds(pad.size)[2]
            for ref in ("R38", "U12", "C31")
            for pad in self.footprints[ref].pads
        )
        pad_left = min(pad.bounds(pad.size)[0] for pad in self.footprints["R35"].pads)
        enable = self.top_trace_contact("U12", "1")
        (escape,) = (
            s for s in self.segments["F.Cu", "ACT_OE_N"] if enable in segment_ends(s)
        )
        (ax, ay), (bx, by) = sorted(segment_ends(escape))
        assert ay == by
        for net in ("X_DIR", "X_STEP"):
            (run,) = (
                s
                for s in self.segments["B.Cu", net]
                if values(s, "start")[0] == values(s, "end")[0]
            )
            (x, top), (_, bottom) = sorted(segment_ends(run))
            half_width = values(run, "width")[0] / 2
            assert ax < x < bx and top < ay < bottom
            assert pad_right < x - half_width and x + half_width < pad_left

    def plated_ground_returns_to_l2(self):
        returns = self.through_via_positions("GND")
        returns.update(
            pad.xy
            for footprint in self.board.footprints
            for pad in footprint.pads
            if pad.net == "GND"
            and pad.kind == "thru_hole"
            and pad.on_layer("In1.Cu")
            and pad.on_layer("In2.Cu")
        )
        return {at for at in returns if in_fill(at, self.ground_fills["In1.Cu"])}

    def test_each_l3_ground_region_has_two_plated_returns_to_l2(self):
        fills = self.ground_fills
        grounded = self.plated_ground_returns_to_l2()
        assert fills["In2.Cu"]
        for region in fills["In2.Cu"]:
            count = sum(at in region for at in grounded)
            assert count >= 2, (
                f"L3 ground region near {region.first_vertex} needs two L2 returns"
            )

    def test_l3_ground_regions_cover_their_local_devices(self, subtests):
        def thermal_lands(ref):
            pads = [
                p
                for p in self.footprints[ref].pads
                if p.kind == "thru_hole" and p.net == "GND"
            ]
            assert pads, ref
            points = [p.xy for p in pads]
            for pad in pads:
                assert pad.shape == "circle"
                x, y = pad.xy
                for i in range(8):
                    angle = i * math.tau / 8
                    points.append(
                        (
                            x + pad.radius * math.cos(angle),
                            y + pad.radius * math.sin(angle),
                        )
                    )
            return points

        usb_contacts = [self.pad_xy("J2", pin) for pin in ("A6", "A7", "B6", "B7")]
        regions = self.ground_fills["In2.Cu"]
        assigned = set()
        for name, points in (
            ("J2 and U3", usb_contacts + [self.pad_xy("U3", "5")]),
            ("U2 and U5", thermal_lands("U2") + thermal_lands("U5")),
            ("U6", thermal_lands("U6")),
        ):
            with subtests.test(region=name):
                matches = [
                    i
                    for i, region in enumerate(regions)
                    if all(at in region for at in points)
                ]
                assert len(matches) == 1
                assert matches[0] not in assigned
                assigned.add(matches[0])

    def test_l3_3v3_plane_connects_regulator_and_driver_feeds(self, subtests):
        regions = plane_fills(self.board, "V3V3")["In2.Cu"]
        assert len(regions) == 1, "3.3 V must be continuous on L3"
        power_vias = self.through_via_positions("V3V3")
        output = self.pad_xy("C5", "1")
        nearby = [at for at in power_vias if math.dist(at, output) < 2]
        assert len(nearby) == 2, "C5 needs two local 3.3 V plane feeds"
        for at in nearby:
            assert self.top_trace_length("V3V3", output, at) < 2
        # Keep the U6 feeds beside C23 / VCC_IO and the MS2 address pin.
        assert {(151.725, 80.09), (153.3, 84.5)} <= power_vias
        for at in power_vias:
            with subtests.test(at=at):
                assert in_fill(at, regions)

    def test_y_dir_has_ground_beyond_both_trace_edges_beside_r4(self):
        supply_pad = self.pad_xy("R4", "1")
        points = [
            point
            for track in self.segments["B.Cu", "Y_DIR"]
            for point in track_samples(track, margin=0.50)
            if math.dist(point, supply_pad) <= 1.5
        ]
        assert points
        for point in points:
            assert in_fill(point, self.ground_fills["In2.Cu"]), point

    def test_l3_supply_passages_into_u6(self):
        # Check the 12 V approach to C21 and the 3.3 V passage beside Y_DIR.
        for net, start, end, width in (
            ("V12", (141.30, 78.90), (141.55, 78.90), 3.0),
            ("V3V3", (149.42, 80.425), (149.58, 80.425), 1.05),
        ):
            supply = plane_fills(self.board, net)["In2.Cu"]
            for at in copper_strip_samples(start, end, width):
                assert in_fill(at, supply), (net, at)

    def test_l3_3v3_feed_across_the_north_edge_keeps_its_width(self):
        supply = plane_fills(self.board, "V3V3")["In2.Cu"]
        # Probe the filled copper from the ESP32 across to the USB side.
        # Connectivity alone also accepts the former 0.49 mm neck.
        for start_x, end_x, width in ((125, 149, 3.3), (149, 162, 4.0)):
            rows = math.ceil(width / 0.25)
            for column in range(4 * (end_x - start_x) + 1):
                x = start_x + column / 4
                for row in range(rows + 1):
                    at = (x, 50.51 + width * row / rows)
                    assert in_fill(at, supply), at

    def test_buck_switch_and_output_capacitors_have_straight_power_paths(
        self, subtests
    ):
        for net, source, dest, axis, width in (
            ("BUCK_SW", ("U1", "2"), ("L1", "1"), 1, 0.55),
            ("V3V3", ("L1", "2"), ("C4", "1"), 0, 1.0),
            ("V3V3", ("C4", "1"), ("C5", "1"), 1, 1.0),
        ):
            with subtests.test(source=source, dest=dest):
                a, b = (self.pad_xy(ref, pin) for ref, pin in (source, dest))
                assert a[axis] == pytest.approx(b[axis], abs=5e-08)
                assert math.dist(a, b) <= 4
                tracks = self.segments["F.Cu", net]
                assert any(
                    {tuple(values(t, "start")), tuple(values(t, "end"))} == {a, b}
                    and values(t, "width")[0] >= width
                    for t in tracks
                )

    def test_buck_feedback_senses_c5_and_returns_at_u1_on_top(self, subtests):
        inductor = self.footprints["L1"]
        assert pad_center(inductor, "2")[0] < pad_center(inductor, "1")[0]
        (fb,) = [p.net for p in self.footprints["U1"].pads if p.number == "4"]
        fb_row = [
            self.pad_xy(ref, pin)
            for ref, pin in (("U1", "4"), ("R44", "1"), ("R43", "2"), ("C35", "2"))
        ]
        for a, b in pairwise(fb_row):
            assert a[1] == pytest.approx(b[1], abs=5e-08)
            assert a[0] < b[0]
            assert self.top_trace_length(fb, a, b) == pytest.approx(
                b[0] - a[0], abs=5e-08
            )
        for net, start, end, max_length in (
            ("V3V3", self.pad_xy("C5", "1"), self.pad_xy("R43", "1"), 12),
            (fb, self.pad_xy("U1", "4"), self.pad_xy("R43", "2"), 6),
            (fb, self.pad_xy("U1", "4"), self.pad_xy("C35", "2"), 8),
            (fb, self.pad_xy("U1", "4"), self.pad_xy("R44", "1"), 3),
            ("GND", self.pad_xy("R44", "2"), self.pad_xy("U1", "1"), 8),
        ):
            with subtests.test(net=net, start=start, end=end):
                length = self.top_trace_length(net, start, end)
                assert length < max_length
        assert self.segments["F.Cu", fb]
        assert not self.through_via_positions(fb)
        assert not in_fill(self.pad_xy("R44", "2"), self.ground_fills["F.Cu"])
        for track in self.segments["F.Cu", fb]:
            for point in track_samples(track):
                assert in_fill(point, self.ground_fills["In1.Cu"]), point

    def test_buck_ddc_lands_keep_mask_clear_of_via_drills(self):
        regulator = self.footprints["U1"]
        footprint = next(
            n for n in children(self.board.tree, "footprint") if n[1] == regulator.land
        )
        (margin,) = values(footprint, "solder_mask_margin")
        assert margin == pytest.approx(0.05, abs=5e-08)
        assert len(regulator.pads) == 6
        for pad in regulator.pads:
            assert pad.size == (1.1, 0.6)
            for at, via in self.vias.items():
                (drill,) = values(via, "drill")
                assert pad.edge_distance(at) - margin - drill / 2 >= 0.125

    def test_cp2102n_bypass_routes_and_supply_feed(self):
        net = "V3V3"
        bridge = self.footprints["U4"]
        for pin, cap, limit in (
            ("5", "C10", 3.6),
            ("6", "C11", 3.6),
            ("7", "C29", 3.6),
            ("7", "C36", 6.0),
        ):
            start = pad_center(bridge, pin)
            end = self.pad_xy(cap, "1")
            assert self.top_trace_length(net, start, end) < limit, cap
        supply = plane_fills(self.board, net)["In2.Cu"]
        feed = pad_center(bridge, "7")
        # The feed passes the two 100 nF pads before turning toward the 4.7 µF bank.
        previous = feed
        for ref in ("C11", "C29"):
            pad = self.pad_xy(ref, "1")
            assert pad[1] == previous[1], ref
            assert self.top_trace_length(net, previous, pad) == pytest.approx(
                pad[0] - previous[0], abs=5e-08
            ), ref
            previous = pad
        first_bulk = self.pad_xy("C36", "1")
        assert self.top_trace_length(net, previous, first_bulk) == pytest.approx(
            shortest_45_length(previous, first_bulk), abs=5e-08
        )
        for pin, rail_net in (("1", net), ("2", "GND")):
            pads = [self.pad_xy(ref, pin) for ref in ("C36", "C37", "C38")]
            for first, second in pairwise(pads):
                assert first[0] == second[0]
                assert self.top_trace_length(rail_net, first, second) == pytest.approx(
                    math.dist(first, second), abs=5e-08
                )
        assert any(
            in_fill(at, supply) and self.top_trace_length(net, feed, at) < 3.0
            for at in self.through_via_positions(net)
        )

    def test_cp2102n_qfn24_matches_silabs_table_7_2(self):
        chip = self.footprints["U4"]
        footprint = next(
            n for n in children(self.board.tree, "footprint") if n[1] == chip.land
        )
        assert values(footprint, "solder_mask_margin") == [0.06]
        leads = [p for p in chip.pads if p.number and p.number != "25"]
        assert len(leads) == 24
        for pad in leads:
            assert sorted(pad.size) == [0.3, 0.85]
            assert pad.on_layer("F.Paste")
        center = next(p for p in chip.pads if p.number == "25")
        assert center.size == (2.55, 2.55)
        assert not center.on_layer("F.Paste")
        windows = [p for p in chip.pads if not p.number and p.on_layer("F.Paste")]
        assert len(windows) == 4
        assert {p.size for p in windows} == {(0.9, 0.9)}
        assert {
            tuple(round(a - b, 2) for (a, b) in zip(p.xy, center.xy, strict=True))
            for p in windows
        } == {(x, y) for x in (-0.6, 0.6) for y in (-0.6, 0.6)}

    def test_x_driver_takes_power_between_pin_and_bypass_capacitor(self):
        net = "V3V3"
        regions = plane_fills(self.board, net)["In2.Cu"]
        feeds = [at for at in self.through_via_positions(net) if in_fill(at, regions)]
        start = self.pad_xy("U5", "15")
        end = self.pad_xy("C16", "1")
        direct = shortest_45_length(start, end)
        assert self.top_trace_length(net, start, end) == pytest.approx(
            direct, abs=5e-08
        )
        via_paths = []
        for at in feeds:
            if math.dist(start, at) < direct:
                to_via = self.top_trace_length(net, start, at)
                to_cap = self.top_trace_length(net, at, end)
                via_paths.append(to_via + to_cap)
        assert min(via_paths, default=math.inf) == pytest.approx(direct, abs=5e-08)

    def test_motor_uart_passes_between_u9_pad_rows_on_top(self):
        net = "TMC_BUS"
        assert not self.through_via_positions(net)
        assert not self.segments["B.Cu", net]
        source = self.pad_xy("R10", "2")
        for ref, pin in (("R11", "2"), ("U5", "14"), ("U6", "14")):
            assert math.isfinite(
                self.top_trace_length(net, source, self.pad_xy(ref, pin))
            ), ref

        u9 = self.footprints["U9"]
        left, lower = pad_center(u9, "4")
        right, upper = pad_center(u9, "1")
        assert upper < source[1]
        assert source[1] < lower
        for track in self.segments["F.Cu", net]:
            (ax, ay), (bx, by) = segment_ends(track)
            if ay == by == source[1] and min(ax, bx) < left and max(ax, bx) > right:
                break
        else:
            pytest.fail("The UART must cross both U9 pad columns between the rows")

    def test_power_led_has_a_direct_feed_from_the_3v3_plane(self):
        # Keep LED current on its own plane feed, away from the buck pickup.
        regions = plane_fills(self.board, "V3V3")["In2.Cu"]
        led_feed = self.pad_xy("R2", "1")
        assert any(
            in_fill(at, regions)
            and math.isfinite(self.top_trace_length("V3V3", led_feed, at))
            for at in self.through_via_positions("V3V3")
        )

    def test_12v_feed_vias_share_the_input_bulk_capacitor_plane(self):
        bulk = self.pad_xy("C1", "1")
        regions = plane_fills(self.board, "V12")["In2.Cu"]
        assert len(regions) == 1, "12 V must be continuous on L3"
        supply = [region for region in regions if bulk in region]
        assert len(supply) == 1, "C1.1 must land on the L3 12 V plane"
        for at in self.through_via_positions("V12"):
            assert in_fill(at, supply), f"Isolated L3 12 V feed at {at}"
        for ref in ("C15", "C22"):
            assert in_fill(self.pad_xy(ref, "1"), supply), ref

    def test_control_tracks_keep_adjacent_ground(self):
        for layer, reference, nets in (
            (
                "F.Cu",
                "In1.Cu",
                (
                    "X_STEP",
                    "X_DIR",
                    "Y_STEP",
                    "Y_DIR",
                    "TMC_BUS",
                    "ESP_RX",
                    "ESP_TX",
                    "TMC_RX",
                    "TMC_TX",
                    "BOOT_N",
                    "BOOT_BASE",
                    "USB_DTR_N",
                    "USB_RTS_N",
                    "SOL_GATE",
                    "SOL_GATE_SINK",
                    "USB_CC1",
                    "USB_CC2",
                    "USB_VBUS",
                    "USB_BRIDGE_RESET_N",
                    "USB_VBUS_SENSE",
                    "X_SENSE_A",
                    "X_SENSE_B",
                    "STATUS_IDLE",
                    "STATUS_ALARM",
                    *INTERLOCK_SIGNALS,
                ),
            ),
            ("B.Cu", "In2.Cu", self.l4_ground_referenced_nets()),
        ):
            for net in nets:
                # The ground zone clears the via land by 0.20 mm or the drill
                # by 0.30 mm. Allow 0.04 mm for rounding at the fill boundary.
                antipads = [
                    (at, via_plane_clearance_radius(v, reference) + 0.04)
                    for at, v in self.vias.items()
                    if values(v, "net") == [net]
                ]
                tracks = self.segments[layer, net]
                for point in samples_outside_antipads(tracks, antipads):
                    assert in_fill(point, self.ground_fills[reference]), (
                        layer,
                        net,
                        point,
                    )

    def test_l4_signals_and_motor_outputs_have_local_ground_returns(self, subtests):
        assert len(self.ground_fills["In1.Cu"]) == 1
        grounded = self.plated_ground_returns_to_l2()
        returns = [
            (region, [at for at in grounded if at in region])
            for region in self.ground_fills["In2.Cu"]
        ]

        def check_launch(at, launch):
            regions = [
                region
                for region, contacts in returns
                if any(math.dist(at, contact) <= 2.0 for contact in contacts)
            ]
            assert launch, "Missing bottom-layer launch samples"
            assert all(in_fill(p, regions) for p in launch), (
                "Launch needs a plated L2 return in its L3 ground region"
            )

        motor_pins = {
            pad.net: pad for ref in ("J3", "J4") for pad in self.footprints[ref].pads
        }
        for net in sorted(set(self.l4_ground_referenced_nets()) | motor_pins.keys()):
            tracks = self.segments["B.Cu", net]
            if not tracks:
                continue
            samples = [p for segment in tracks for p in track_samples(segment)]
            for at in self.through_via_positions(net):
                land_radius = values(self.vias[at], "size")[0] / 2
                if not any(math.dist(p, at) <= land_radius for p in samples):
                    continue
                with subtests.test(net=net, via=at):
                    radius = via_plane_clearance_radius(self.vias[at], "In2.Cu")
                    check_launch(
                        at,
                        [
                            p
                            for p in samples
                            if radius + 0.06 <= math.dist(p, at) <= radius + 0.25
                        ],
                    )
            if net in motor_pins:
                pad = motor_pins[net]
                with subtests.test(net=net, connector_pin=pad.xy):
                    # The L3 ground pour clears the actual pad outline by 0.20 mm.
                    check_launch(
                        pad.xy,
                        [p for p in samples if 0.26 <= pad.edge_distance(p) <= 0.45],
                    )

    def test_outer_motor_outputs_run_straight_to_their_connector_pads(self, subtests):
        for connector, pin in (("J3", "1"), ("J3", "4"), ("J4", "4")):
            with subtests.test(connector=connector, pin=pin):
                (pad,) = (p for p in self.footprints[connector].pads if p.number == pin)
                (run,) = self.segments["B.Cu", pad.net]
                ends = segment_ends(run)
                launch, landing = sorted(ends, key=lambda xy: xy[1])
                assert self.through_via_positions(pad.net) == {launch}
                assert launch[0] == landing[0]
                (width,) = values(run, "width")
                assert pad.edge_distance(landing) + width / 2 <= 1e-06
                if pin == "4":
                    assert landing == pad.xy

    def test_motor_outputs_keep_adjacent_ground_to_connectors(self, subtests):
        for connector in ("J3", "J4"):
            for pad in self.footprints[connector].pads:
                with subtests.test(connector=connector, pin=pad.number, net=pad.net):
                    (via,) = self.through_via_positions(pad.net)
                    for layer, reference in (("F.Cu", "In1.Cu"), ("B.Cu", "In2.Cu")):
                        tracks = self.segments[layer, pad.net]
                        assert tracks
                        radius = (
                            via_plane_clearance_radius(self.vias[via], reference) + 0.04
                        )
                        for point in samples_outside_antipads(tracks, [(via, radius)]):
                            # The reference plane clears the plated connector land by 0.20 mm.
                            if pad.edge_distance(point) > 0.20 + 0.04:
                                assert in_fill(point, self.ground_fills[reference]), (
                                    pad.net,
                                    reference,
                                    point,
                                )

    def test_input_tvs_has_two_local_returns_to_input_ground(self):
        bulk = self.pad_xy("C1", "2")
        jack = self.pad_xy("J1", "2")
        anode = self.pad_xy("D2", "2")
        (input_ground,) = [
            r for r in self.ground_fills["In1.Cu"] if bulk in r and jack in r
        ]
        returns = [
            at
            for at in self.through_via_positions("GND")
            if math.dist(at, anode) <= 2.5 and at in input_ground
        ]
        top = self.ground_fills["F.Cu"]
        direct = [
            at
            for at in returns
            if all(in_fill(p, top) for p in copper_strip_samples(anode, at, 0.8))
        ]
        assert len(direct) >= 2, "D2 needs two short, wide returns to L2"

    def test_usb_c_breakout_vias_and_ground_returns(self):
        fills = self.ground_fills
        u3_ground = self.pad_xy("U3", "3")
        (usb_region,) = [region for region in fills["In2.Cu"] if u3_ground in region]
        nearest = set()
        for pin in ("3", "8"):
            start = self.pad_xy("U3", pin)
            nearby_vias = [
                via
                for via in self.through_via_positions("GND")
                if math.dist(start, via) < 1.5
            ]
            length, via = min(
                (
                    self.top_trace_length("GND", start, via),
                    via,
                )
                for via in nearby_vias
            )
            assert length < 1.1
            assert in_fill(via, fills["In1.Cu"])
            nearest.add(via)
        assert len(nearest) == 2
        # Count connected stitching in each part of the socket breakout.
        local_stitches = [
            at
            for at in self.through_via_positions("GND")
            if at in usb_region
            and all(in_fill(at, fills[layer]) for layer in ("In1.Cu", "B.Cu"))
        ]
        for west, east, north, south, minimum in (
            (155.5, 159.0, 61.0, 65.6, 5),
            (159.0, 161.0, 60.0, 64.0, 2),
            (163.0, 166.0, 61.0, 65.0, 3),
        ):
            count = sum(
                west < x < east and north < y < south for x, y in local_stitches
            )
            assert count >= minimum
        shell = [p for p in self.footprints["J2"].pads if p.number == "SH"]
        assert len(shell) == 4
        for pad in shell:
            assert pad.net == "GND"
            assert in_fill(pad.xy, fills["In1.Cu"])
            assert pad.xy in usb_region
        plated_returns = [
            at
            for at in self.through_via_positions("GND")
            if at in usb_region and in_fill(at, fills["In1.Cu"])
        ]
        for net, _, _ in USB_C_CONTACTS:
            vias = {at: v for at, v in self.vias.items() if values(v, "net") == [net]}
            for at in vias:
                assert (
                    sum(math.dist(at, stitch) < 1.0 for stitch in plated_returns) >= 2
                )
            for via in vias.values():
                (tenting,) = children(via, "tenting")
                for side in ("front", "back"):
                    assert str(values(tenting, side)[0]) == "yes"
                for treatment in ("filling", "capping"):
                    assert str(values(via, treatment)[0]) == "no"
                assert values(via, "size") == [0.6]
                assert values(via, "drill") == [0.3]
                assert values(via, "layers") == ["F.Cu", "B.Cu"]
            # Start/end-only lands leave the drill plus 0.30 mm clearance on
            # each inner plane. Allow 0.01 mm for KiCad's polygon approximation.
            antipad_radius = 0.30 / 2 + 0.30 + 0.01
            antipads = [(at, antipad_radius) for at in vias]
            for signal, reference in (("F.Cu", "In1.Cu"), ("B.Cu", "In2.Cu")):
                samples = list(
                    samples_outside_antipads(self.segments[signal, net], antipads)
                )
                assert bool(samples) == (signal == "F.Cu" or bool(vias)), (signal, net)
                for point in samples:
                    assert in_fill(point, fills[reference]), (net, point)
