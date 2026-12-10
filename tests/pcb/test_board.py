"""Geometry regressions for footprint placement and USB-C routing."""

import heapq
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path
from typing import Any

import pytest
from sexpdata import Symbol

from pcb.tools.board_data import (
    check_paste,
    pad_center,
    pad_drill_hit,
    placement,
    read_drill,
    write_via_fill_layer,
)
from pcb.tools.inspection_views import (
    board_edges,
    line_intersects_box,
    lines_intersect,
    nearest_point,
)
from pcb.tools.kicad_board import (
    Board,
    Footprint,
    Point,
    SExpr,
    children,
    read_kicad,
    values,
)
from pcb.tools.routing_labels import bounds

PCB = Path(__file__).resolve().parents[2] / "pcb"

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
    start, end = segment_ends(segment)
    return copper_strip_samples(start, end, width)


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


def test_drill_hit_before_tool_selection(tmp_path):
    drill = tmp_path / "unselected.drl"
    drill.write_text("METRIC\nT1C0.600\nG90\nX1Y2\nT1\n", encoding="ascii")
    with pytest.raises(ValueError, match="Drill hit before tool selection"):
        read_drill(drill)


def test_paste_flash_before_aperture_selection(tmp_path, pcb_board):
    paste = tmp_path / "unselected.gbr"
    paste.write_text(
        "%MOMM*%\n%FSLAX46Y46*%\n%ADD10C,0.30*%\nX1Y2D03*\nD10*\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="Paste flash before aperture selection"):
        check_paste(pcb_board, paste)


@pytest.mark.slow  # Parses the full board and checks routed geometry.
class TestPlacementGeometry:
    board: Board
    project: dict[str, Any]
    footprints: dict[str, Footprint]
    footprint_nodes: dict[str, SExpr]
    vias: dict[Point, SExpr]
    ground_fills: dict[str, list[CopperRegion]]
    power_planes: dict[str, list[CopperRegion]]
    through_vias: dict[str, set[Point]]
    segments: dict[tuple[str, str], list[SExpr]]

    @pytest.fixture(scope="class", autouse=True)
    def setup_geometry(self, pcb_board):
        cls = type(self)
        cls.board = pcb_board
        cls.project = json.loads(
            (PCB / "kicad/PCW-MC-01.kicad_pro").read_text(encoding="utf-8")
        )
        cls.footprints = {f.ref: f for f in cls.board.footprints}
        cls.footprint_nodes = dict(
            zip(cls.footprints, children(cls.board.tree, "footprint"), strict=True)
        )
        cls.vias = {tuple(values(v, "at")): v for v in children(cls.board.tree, "via")}
        cls.through_vias = defaultdict(set)
        for at, via in cls.vias.items():
            if values(via, "layers") == ["F.Cu", "B.Cu"]:
                (net,) = values(via, "net")
                cls.through_vias[net].add(at)
        cls.ground_fills = plane_fills(cls.board, "GND")
        cls.power_planes = {
            net: plane_fills(cls.board, net)["In2.Cu"] for net in ("V3V3", "V12")
        }
        cls.segments = defaultdict(list)
        for segment in children(cls.board.tree, "segment"):
            (layer,) = values(segment, "layer")
            (net,) = values(segment, "net")
            cls.segments[layer, net].append(segment)

    def through_via_positions(self, net):
        return self.through_vias[net].copy()

    def nearest_via(self, net, point):
        return min(self.through_vias[net], key=lambda at: math.dist(point, at))

    def assert_passive(self, ref, value, net1, net2):
        part = self.footprints[ref]
        assert part.fields["Value"] == value, ref
        assert {p.number: p.net for p in part.pads} == {"1": net1, "2": net2}, ref

    def single_pad(self, ref, pin):
        (pad,) = (p for p in self.footprints[ref].pads if p.number == pin)
        return pad

    def pad_xy(self, ref, pin):
        return pad_center(self.footprints[ref], pin)

    def top_trace_length(self, net, start, end, *, segments=None, min_width=0):
        if segments is None:
            segments = self.segments["F.Cu", net]
        if min_width:
            segments = (s for s in segments if values(s, "width")[0] >= min_width)
        return planar_trace_length(segments, ("F.Cu", start), ("F.Cu", end))

    def assert_straight_top_trace(self, net, start, end, *, min_width=0):
        length = self.top_trace_length(net, start, end, min_width=min_width)
        assert length == pytest.approx(math.dist(start, end), abs=5e-08), (
            net,
            start,
            end,
        )

    def assert_shortest_top_route(self, net, start, end, *, min_width, max_length):
        length = self.top_trace_length(net, start, end, min_width=min_width)
        assert length == pytest.approx(shortest_45_length(start, end), abs=5e-08)
        assert length < max_length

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
        return self.pad_contact(self.single_pad(ref, pin))

    def pad_contact(self, pad):
        contacts = set()
        for track in self.segments["F.Cu", pad.net]:
            for key in ("start", "end"):
                at = tuple(values(track, key))
                distance = pad.edge_distance(at)
                if distance <= 0:
                    assert distance + values(track, "width")[0] / 2 <= 1e-06, (
                        pad.net,
                        pad.number,
                        at,
                    )
                    contacts.add(at)
        if pad.xy in contacts:
            return pad.xy
        assert len(contacts) == 1, (pad.net, pad.number, contacts)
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

    def test_rotated_usb_pad_positions(self):
        assert self.pad_xy("J1", "B8") == (163.14, 64.75)
        assert self.pad_xy("U4", "1") == (152.42, 60.97)

    def library_footprint(self, ref):
        library, name = self.footprints[ref].land.split(":")
        return read_kicad(
            PCB / "kicad/libraries" / f"{library}.pretty" / f"{name}.kicad_mod"
        )

    def test_usb_c_contact_lands_match_hro_drawing(self, subtests):
        # HRO TYPE-C-31-M-12, component side. Each pair shares one land.
        row = (
            (-3.20, ("A1", "B12")),
            (-2.40, ("A4", "B9")),
            (-1.75, ("B8",)),
            (-1.25, ("A5",)),
            (-0.75, ("B7",)),
            (-0.25, ("A6",)),
            (0.25, ("A7",)),
            (0.75, ("B6",)),
            (1.25, ("A8",)),
            (1.75, ("B5",)),
            (2.40, ("A9", "B4")),
            (3.20, ("A12", "B1")),
        )
        for source, footprint, angle in (
            ("board", self.footprint_nodes["J1"], self.footprints["J1"].angle),
            ("library", self.library_footprint("J1"), 0),
        ):
            pads = children(footprint, "pad")
            pegs = [p for p in pads if str(p[2]) == "np_thru_hole"]
            assert all(values(p, "drill") == [0.60] for p in pegs)
            left, right = sorted(values(p, "at")[:2] for p in pegs)
            assert right[0] - left[0] == pytest.approx(5.78)
            assert left[1] == right[1]
            mid_x = (left[0] + right[0]) / 2
            contacts = [p for p in pads if str(p[2]) == "smd" and p[1]]
            assert sorted(p[1] for p in contacts) == sorted(
                pin for _, pins in row for pin in pins
            )
            by_pin = {p[1]: p for p in contacts}
            for offset_x, pins in row:
                # The shared lands use 0.04 mm of HRO's ±0.05 mm tolerance
                # at the peg side to maintain the 0.25 mm hole clearance.
                width, near = (0.60, 0.54) if len(pins) == 2 else (0.30, 0.50)
                for pin in pins:
                    with subtests.test(source=source, pin=pin):
                        pad = by_pin[pin]
                        x, y, *rotation = values(pad, "at")
                        w, length = values(pad, "size")
                        assert x - mid_x == pytest.approx(offset_x)
                        assert w == width
                        assert left[1] - y - length / 2 == pytest.approx(near)
                        assert left[1] - y + length / 2 == pytest.approx(1.64)
                        assert (rotation[0] if rotation else 0) % 180 == angle % 180
                        assert str(pad[3]) == "roundrect"
                        assert values(pad, "roundrect_rratio") == [0.25]
                        assert {"F.Cu", "F.Mask", "F.Paste"} <= set(
                            values(pad, "layers")
                        )

    def test_usb_c_board_edge_and_shield_slots_match_hro_drawing(self):
        usb = self.footprints["J1"]
        # HRO C165948 dimensions the board edge from the two locating pegs.
        right = max(
            x
            for (x, y1), (x2, y2) in board_edges(self.board)
            if x == x2 and min(y1, y2) < usb.xy[1] < max(y1, y2)
        )
        pegs = [pad for pad in usb.pads if pad.kind == "np_thru_hole"]
        assert len(pegs) == 2
        assert all(right - peg.xy[0] == pytest.approx(5.79) for peg in pegs)
        slots = sorted((p for p in usb.pads if p.number == "SH"), key=lambda p: p.xy)
        assert [p.drill for p in slots] == [(0.60, 1.70)] * 2 + [(0.60, 1.40)] * 2
        for upper, lower in (slots[:2], slots[2:]):
            assert lower.xy[1] - upper.xy[1] == pytest.approx(8.65)
        for pad in slots:
            offset = -0.50 if pad.drill[1] == 1.70 else 3.68
            assert pad.xy[0] - pegs[0].xy[0] == pytest.approx(offset)
            assert pad.angle % 180 == 90
            for land, hole in zip(pad.size, pad.drill, strict=True):
                assert (land - hole) / 2 == pytest.approx(0.15)

    def test_wave_solder_placements_align_with_the_catalog(self, pcb_catalog):
        # Catalog placement origins relative to pin 1, in board coordinates.
        for ref, code, dx, dy, rotation in (
            ("C22", "C107639", 0, -1.75, 90),
            ("C29", "C107639", 0, -1.75, 90),
            ("C36", "C107639", 0, -1.75, 90),
            ("J3", "C2686352", 3.25, 0, 270),
            ("J4", "C566013", -3.75, 0, 180),
            ("J5", "C566013", -3.75, 0, 180),
            ("J2", "C474881", 0, 2.5, 270),
        ):
            footprint = self.footprints[ref]
            assert footprint.fields["LCSC"] == code
            part = pcb_catalog[code]
            assert part["Package"].partition(",")[0] == "Plugin"
            x, y = footprint.xy
            native = {
                "Side": "top",
                "PosX": str(x),
                "PosY": str(-y),
                "Rot": str(footprint.angle),
            }
            (_, mid_x, mid_y, _, angle), _ = placement(footprint, part, native)
            pin_x, pin_y = self.pad_xy(ref, "1")
            assert (float(mid_x), -float(mid_y)) == pytest.approx(
                (pin_x + dx, pin_y + dy)
            )
            assert float(angle) == rotation

    def test_radial_capacitor_negative_pads_face_the_top_edge(self):
        for ref in ("C22", "C29", "C36"):
            pads = {p.number: p for p in self.footprints[ref].pads}
            positive, negative = pads["1"], pads["2"]
            assert (positive.net, positive.shape) == ("V12", "roundrect")
            assert (negative.net, negative.shape) == ("GND", "circle")
            assert negative.xy == pytest.approx((positive.xy[0], positive.xy[1] - 3.5))

    def test_rotated_slot_matches_kicad_drill_export(self, tmp_path):
        # KiCad 10.0.8 export of J1's 0.6 × 1.7 mm slot rotated to 37 degrees.
        pad = next(p for p in self.footprints["J1"].pads if p.drill == (0.6, 1.7))
        expected = pad_drill_hit(replace(pad, xy=(162.91, 67.32), angle=37))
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
        assert switch.xy == (115.45, 53.1)
        assert math.dist(pad_center(switch, "1"), (115.45, 55.0)) == pytest.approx(
            0, abs=5e-08
        )

    def test_schematic_references(self):
        def reference(node):
            return next(p[2] for p in children(node, "property") if p[1] == "Reference")

        # The last path segment identifies the symbol, even after reannotation.
        footprints = {}
        for node in children(self.board.tree, "footprint"):
            if path := values(node, "path", []):
                ref = reference(node)
                assert ref not in footprints, ref
                footprints[ref] = path[0].rsplit("/", 1)[-1]

        symbols = {}
        for sheet in (PCB / "kicad").rglob("*.kicad_sch"):
            tree = read_kicad(sheet)
            for symbol in children(tree, "symbol"):
                if values(symbol, "on_board") == [Symbol("yes")]:
                    ref = reference(symbol)
                    assert ref not in symbols, (sheet, ref)
                    symbols[ref] = values(symbol, "uuid")[0]
                    # KiCad also stores the annotated name in each project instance.
                    instance_refs = [
                        values(path, "reference")[0]
                        for project in children(values(symbol, "instances"), "project")
                        for path in children(project, "path")
                    ]
                    assert set(instance_refs) == {ref}, (sheet, ref, instance_refs)
            for note in children(tree, "text"):
                for target in re.findall(r"\$\{([^}]+):REFERENCE\}", note[1]):
                    assert target in footprints.values(), (sheet, note[1])
                # Test points are PCB-only and have no schematic symbol to link.
                for ref in re.findall(r"\b(?:[CDFJLQRU]|SW|TP)\d+\b", note[1]):
                    assert ref.startswith("TP") and ref in self.footprints, (sheet, ref)
        assert symbols == footprints

    def test_front_recovery_probes(self):
        io, ground = (self.footprints[ref].pads[0] for ref in ("TP5", "TP6"))
        assert io.xy[1] == ground.xy[1]
        assert ground.xy[0] - io.xy[0] == pytest.approx(2.5, abs=5e-08)
        recovery = {"TP5": ("BOOT_N", "IO0"), "TP6": ("GND", "GND")}
        for node in children(self.board.tree, "footprint"):
            props = {p[1]: p for p in children(node, "property")}
            ref = props["Reference"][2]
            if ref not in recovery:
                continue
            net, label = recovery[ref]
            (probe,) = self.footprints[ref].pads
            assert probe.net == net
            assert probe.shape == "circle" and probe.size == (1, 1)
            assert set(probe.layers) == {"F.Cu", "F.Mask"}
            legend = props["Value"]
            assert legend[2] == label and values(legend, "layer") == ["F.SilkS"]
            assert not children(legend, "hide")
            assert math.hypot(*values(legend, "at")[:2]) < 3

        assert any(
            self.top_trace_length("GND", ground.xy, via) <= 2
            and in_fill(via, self.ground_fills["In1.Cu"])
            for via in self.through_via_positions("GND")
            if math.dist(ground.xy, via) <= 2
        )

    def test_boot_trace_runs_on_top_through_the_status_resistor_pad_gaps(self):
        net = "BOOT_N"
        pullup = self.pad_xy("R10", "2")
        collector = self.pad_xy("Q2", "3")
        gpio = self.pad_xy("U3", "25")
        assert pullup[0] == collector[0]
        self.assert_straight_top_trace(net, pullup, collector)
        self.assert_straight_top_trace(net, gpio, (collector[0], gpio[1]))
        tracks = [segment_ends(s) for s in self.segments["F.Cu", net]]
        r28 = bounds([pad.bounds(pad.size) for pad in self.footprints["R28"].pads])
        assert not any(line_intersects_box(track, r28) for track in tracks)
        for ref in ("R29", "R27"):
            gap = (self.pad_xy(ref, "1"), self.pad_xy(ref, "2"))
            assert any(
                a[0] == b[0] == collector[0] and lines_intersect((a, b), gap)
                for a, b in tracks
            ), ref

    def test_boot_recovery_probe_connects_directly_to_gpio0_on_top(self):
        net = "BOOT_N"
        gpio = self.pad_xy("U3", "25")
        (probe,) = self.footprints["TP5"].pads
        assert not self.through_via_positions(net)
        assert not self.segments["B.Cu", net]
        self.assert_straight_top_trace(net, gpio, probe.xy)
        for point in (probe.xy, *rim_samples(probe.xy, probe.size)):
            assert in_fill(point, self.ground_fills["In1.Cu"]), point

    @pytest.mark.parametrize(
        ("ref", "nets"), [("R10", ("Y_DIR", "Y_STEP")), ("Q2", ("ESP_TX", "ESP_RX"))]
    )
    def test_bottom_traces_are_visible_beside_the_footprint(self, ref, nets):
        pads = self.footprints[ref].pads
        for net in nets:
            for trace in self.segments["B.Cu", net]:
                margin = 0.5 + values(trace, "width")[0] / 2
                footprint = bounds([pad.bounds(pad.size, margin) for pad in pads])
                assert not line_intersects_box(segment_ends(trace), footprint), net

    def test_boot_pullup_supply_via_lands_fully_in_l3_power(self):
        net = "V3V3"
        pad = self.pad_xy("R10", "1")
        feeds = self.through_via_positions(net)
        (via,) = (
            end
            for ends in map(segment_ends, self.segments["F.Cu", net])
            if pad in ends
            for end in ends
            if end in feeds
        )
        (supply,) = self.power_planes[net]
        diameter = values(self.vias[via], "size")[0]
        # A via straddling the plane edge can pass a centre-only check.
        for rim in rim_samples(via, (diameter, diameter)):
            assert rim in supply, rim

    def test_input_fuse_has_direct_top_layer_power_paths(self, subtests):
        for net, start, end, limit in (
            ("VIN_RAW", ("J3", "1"), ("F1", "1"), 6.9),
            ("VIN_FUSED", ("F1", "2"), ("Q5", "5"), 2.8),
        ):
            with subtests.test(net=net):
                assert not self.through_via_positions(net)
                a, b = self.pad_xy(*start), self.pad_xy(*end)
                self.assert_shortest_top_route(
                    net, a, b, min_width=1.5, max_length=limit
                )
                if net == "VIN_FUSED":
                    assert a[0] == b[0]

    def test_reverse_polarity_gate_clamp_routes_horizontally_to_q5(self, subtests):
        for net, diode_pin, mosfet_pin in (("V12", "1", "1"), ("REV_GATE", "2", "4")):
            with subtests.test(net=net):
                diode = self.top_trace_contact("D6", diode_pin)
                mosfet = self.pad_xy("Q5", mosfet_pin)
                assert diode[1] == mosfet[1]
                assert math.dist(diode, mosfet) < 3.0
                self.assert_straight_top_trace(net, diode, mosfet)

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
        assert self.footprints["U5"].fields["MPN"] == "TPD4E05U06DQAR"
        clamp = nets("U5")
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
            ("R14", "22.1k", "USB_VBUS", bridge["8"]),
            ("R12", "47.5k", bridge["8"], "GND"),
            ("R13", "1k", "V3V3", bridge["9"]),
        ):
            assert self.footprints[ref].fields["Value"] == value
            assert nets(ref) == {"1": net1, "2": net2}
        for ref in ("C15", "C13", "C14", "C12", "C11", "C10"):
            assert nets(ref) == {"1": "V3V3", "2": "GND"}
            expected = "100n / 16V" if ref in {"C15", "C13", "C14"} else "4.7u / 16V"
            assert self.footprints[ref].fields["Value"] == expected

    def test_usb_vbus_divider_has_short_top_layer_connections(self, subtests):
        for net, start, end, limit in (
            ("USB_VBUS", ("J1", "B4"), ("R14", "1"), 5.1),
            ("USB_VBUS_SENSE", ("R14", "2"), ("U4", "8"), 2.2),
        ):
            with subtests.test(net=net):
                a, b = (self.pad_xy(ref, pin) for ref, pin in (start, end))
                length = self.top_trace_length(net, a, b)
                assert length < limit
                assert length == pytest.approx(shortest_45_length(a, b), abs=5e-08)

    def test_usb_c_duplicate_contact_ties(self):
        connector = self.footprints["J1"]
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
        assert upper[0] == lower[0]
        (crossing,) = self.segments["B.Cu", minus]
        assert set(segment_ends(crossing)) == {upper, lower}
        assert values(crossing, "width") == [0.364]
        assert lower[1] - upper[1] <= 1.5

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
            ("USB_CC1", "A5", "R16"),
            ("USB_CC2", "B5", "R15"),
        ):
            with subtests.test(net=net):
                self.assert_passive(resistor, "5.1k", net, "GND")
                pads = [self.single_pad("J1", contact), self.single_pad(resistor, "1")]
                assert pads[0].net == net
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
        a9, a4 = (self.pad_xy("J1", pin) for pin in ("A9", "A4"))
        right = [
            s
            for s in self.segments["F.Cu", net]
            if min(values(s, "start")[0], values(s, "end")[0]) >= a9[0]
        ]
        assert len(right) <= 5
        assert self.top_trace_length(net, a9, a4, segments=right) < 7.8
        clamp = self.pad_xy("U5", "5")
        bypass = self.pad_xy("C16", "1")
        assert self.top_trace_length(net, clamp, bypass) < 1.5
        for pin, limit in (("A4", 5.0), ("A9", 12.8)):
            start = self.pad_xy("J1", pin)
            with subtests.test(pin=pin):
                assert self.top_trace_length(net, start, clamp) < limit

    @pytest.mark.parametrize("ref", ["R32", "R33", "R37", "R38"])
    def test_shunt_lands_match_fojan_frm_1206(self, ref):
        # FOJAN FJ-JS-3004-V1.0 p. 2, standard 1206 (a, b, L).
        sense, ground = (self.single_pad(ref, pin) for pin in ("1", "2"))
        for pad in (sense, ground):
            assert pad.size == (1.7, 1.8)
            assert {"F.Cu", "F.Mask", "F.Paste"} <= set(pad.layers)
        assert math.dist(sense.xy, ground.xy) - sense.size[0] == pytest.approx(1.6)

    def test_shunts_have_separate_local_ground_returns(self):
        # TMC2209 §21.2. Preserve the two direct L2 connections per shunt.
        used: set[tuple[float, float]] = set()
        for ref in ("R32", "R33", "R37", "R38"):
            pad = self.single_pad(ref, "2")
            assert pad.net == "GND"
            assert self.footprints[ref].fields["MPN"] == "FRM121WFR100TM"
            returns = {
                via
                for via in self.through_vias["GND"]
                if math.dist(via, pad.xy) < 1.5
                and in_fill(via, self.ground_fills["In1.Cu"])
                and all(
                    in_fill(point, self.ground_fills["F.Cu"])
                    for point in copper_strip_samples(pad.xy, via, 0.4)
                )
            }
            assert len(returns) >= 2, ref
            assert used.isdisjoint(returns), ref
            used.update(returns)

    def test_x_driver_shunt_paths_match_at_each_track_width(self):
        paths = []
        for net, pin, resistor in (
            ("X_SENSE_A", "23", "R32"),
            ("X_SENSE_B", "27", "R33"),
        ):
            by_width: dict[float, float] = defaultdict(float)
            for track in self.segments["F.Cu", net]:
                (width,) = values(track, "width")
                by_width[width] += math.dist(*segment_ends(track))
            start = self.pad_xy("U9", pin)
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
        # Follow each lane from its bridge pad to the clamp. Check the pitch of
        # the vertical, diagonal and horizontal sections, including the fanout.
        fanouts = []
        for net, pin, clamp_pin in ((plus, "3", "2"), (minus, "4", "1")):
            node = self.pad_xy("U4", pin)
            end = self.pad_xy("U5", clamp_pin)
            tracks = []
            while node != end:
                (track,) = [
                    s
                    for s in self.segments["F.Cu", net]
                    if s not in tracks and node in segment_ends(s)
                ]
                tracks.append(track)
                assert values(track, "width") == [width]
                a, b = segment_ends(track)
                node = b if a == node else a
            assert len(tracks) == 3
            fanouts.append(tracks)
        for first, second in zip(*fanouts, strict=True):
            assert overlapping_track_pitch(first, second) - width == pytest.approx(
                gap, abs=1e-6
            )

        # Continue across the clamp and along the connector breakout.
        for x in (159.13, 160.37, 161.17, 161.87):
            with subtests.test(x=x):
                pair = []
                for net, pin in ((plus, "A6"), (minus, "A7")):
                    _, lane_y = self.pad_xy("J1", pin)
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

    def test_usb_main_pair_runs_on_top_over_l2_from_j1_through_u5_to_u4(self, subtests):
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
                        ("J1", contact),
                        ("U5", entry),
                        ("U5", clamp),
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
                start = self.pad_xy("J1", pin)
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
            ("C15", 0.8),
            ("C13", 1.8),
            ("C14", 0.8),
            ("C16", 0.9),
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
            ("USB_DTR_N", "23", (("R9", "2", 3.2), ("Q2", "2", 5.25))),
            ("USB_RTS_N", "19", (("R6", "2", 9.0), ("R8", "1", 3.7), ("Q1", "2", 6.0))),
        ):
            start = self.pad_xy("U4", bridge_pin)
            assert not self.through_via_positions(net), net
            for ref, pin, limit in destinations:
                with subtests.test(net=net, ref=ref):
                    end = self.top_trace_contact(ref, pin)
                    assert self.top_trace_length(net, start, end) < limit

    def test_q2_reset_resistors_route_straight_down_to_the_pads(self):
        assert self.footprints["Q2"].angle % 360 == 270
        for net, ref, pin, q2_pin in (
            ("USB_DTR_N", "R7", "1", "2"),
            ("BOOT_BASE", "R8", "2", "1"),
        ):
            start = self.pad_xy(ref, pin)
            end = self.pad_xy("Q2", q2_pin)
            assert start[0] == end[0] and start[1] < end[1]
            self.assert_straight_top_trace(net, start, end)

        net = "USB_DTR_N"
        bridge, emitter, resistor = (
            self.pad_xy("U4", "23"),
            self.pad_xy("Q2", "2"),
            self.pad_xy("R7", "1"),
        )
        assert self.top_trace_length(net, bridge, resistor) == pytest.approx(
            self.top_trace_length(net, bridge, emitter) + math.dist(emitter, resistor)
        )

    def test_usb_bridge_divider_and_reset_control_connections_are_direct(self):
        for net, start, end in (
            ("USB_VBUS_SENSE", ("R12", "1"), ("R14", "2")),
            ("USB_RTS_N", ("R8", "1"), ("U4", "19")),
        ):
            self.assert_straight_top_trace(net, self.pad_xy(*start), self.pad_xy(*end))
        net = "USB_DTR_N"
        bridge, pullup = self.pad_xy("U4", "23"), self.pad_xy("R9", "2")
        branch = (pullup[0], bridge[1])
        self.assert_straight_top_trace(net, bridge, branch)
        self.assert_straight_top_trace(net, branch, pullup)

    def test_step_pulldowns_lie_on_the_route_to_each_driver(self, subtests):
        for net, gpio, resistor, driver in (
            ("X_STEP", "10", "R31", "U9"),
            ("Y_STEP", "33", "R36", "U10"),
        ):
            with subtests.test(net=net):
                source = self.pad_xy("U3", gpio)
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

    def test_motor_channels_match_placement_and_routing(self, subtests):
        x_driver, y_driver = (self.footprints[ref] for ref in ("U9", "U10"))
        dx = y_driver.xy[0] - x_driver.xy[0]
        dy = y_driver.xy[1] - x_driver.xy[1]

        def on_y(point):
            return round(point[0] + dx, 6), round(point[1] + dy, 6)

        assert x_driver.angle == y_driver.angle
        pairs = [("J4", "J5"), ("R32", "R37"), ("R33", "R38"), ("R31", "R36")]
        pairs.extend((f"C{i}", f"C{i + 7}") for i in range(23, 30))
        for x_ref, y_ref in pairs:
            with subtests.test(component=y_ref):
                x_part, y_part = self.footprints[x_ref], self.footprints[y_ref]
                assert x_part.angle == y_part.angle
                assert on_y(x_part.xy) == y_part.xy
                assert on_y(self.pad_xy(x_ref, "1")) == self.pad_xy(y_ref, "1")

        for name in (
            "A1",
            "A2",
            "B1",
            "B2",
            "SENSE_A",
            "SENSE_B",
            "CPO",
            "CPI",
            "VCP",
            "5VOUT",
        ):
            x_net, y_net = f"X_{name}", f"Y_{name}"
            with subtests.test(net=y_net):
                for layer in ("F.Cu", "B.Cu"):
                    expected = sorted(
                        (
                            sorted(on_y(p) for p in segment_ends(s)),
                            values(s, "width")[0],
                        )
                        for s in self.segments[layer, x_net]
                    )
                    actual = sorted(
                        (sorted(segment_ends(s)), values(s, "width")[0])
                        for s in self.segments[layer, y_net]
                    )
                    assert actual == expected
                assert self.through_via_positions(y_net) == {
                    on_y(p) for p in self.through_via_positions(x_net)
                }

    def test_x_driver_charge_pump_traces_are_short_and_matched(self):
        lengths = []
        for net, pin, cap_pin in (("X_CPO", "4", "1"), ("X_CPI", "5", "2")):
            start = self.top_trace_contact("U9", pin)
            landing = self.top_trace_contact("C27", cap_pin)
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
                    resistor = "R31" if net == "X_STEP" else "R36"
                    pad = self.pad_xy(resistor, "1")
                    length = self.multilayer_trace_length(
                        net, ("B.Cu", corner), ("F.Cu", pad)
                    )
                    assert length == pytest.approx(math.dist(corner, pad), abs=5e-08)

    def test_status_lights_run_on_top_from_gpio_to_each_led_row(self, subtests):
        for idle, alarm in (("R29", "R27"), ("D5", "D4")):
            assert self.footprints[idle].xy[0] == self.footprints[alarm].xy[0]
        assert self.pad_xy("R28", "1")[1] == self.pad_xy("R28", "2")[1]
        for net, pin, pull, series, led in (
            ("STATUS_IDLE", "30", "R28", "R29", "D5"),
            ("STATUS_ALARM", "31", "R26", "R27", "D4"),
        ):
            with subtests.test(net=net):
                assert not self.through_via_positions(net)
                gpio = self.pad_xy("U3", pin)
                tap = self.top_trace_contact(pull, "1")
                end = self.pad_xy(series, "1")
                to_tap = self.top_trace_length(net, gpio, tap)
                total = self.top_trace_length(net, gpio, end)
                assert total < 9.5
                assert total == pytest.approx(to_tap + math.dist(tap, end), abs=5e-08)
                output = self.pad_xy(series, "2")
                anode = self.single_pad(led, "2")
                row = (tap, end, output, anode.xy, self.pad_xy(led, "1"))
                assert all(y == tap[1] for _, y in row)
                assert all(a[0] < b[0] for a, b in pairwise(row))
                self.assert_straight_top_trace(anode.net, output, anode.xy)

    def test_bridge_uart_uses_one_bottom_run_between_two_short_top_fanouts(
        self, subtests
    ):
        pads = [pad for ref in ("R7", "R8") for pad in self.footprints[ref].pads]
        left_edge, _, right_edge, lower_edge = bounds([p.bounds(p.size) for p in pads])
        lanes = {}
        for net, ref, pin, bridge_pin, max_segments in (
            ("ESP_TX", "R5", "2", "20", 2),
            ("ESP_RX", "U3", "34", "21", 3),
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
                assert len(bottom) <= max_segments
                # Both tracks pass below the full projected pad rows. RX can
                # use a second diagonal beyond R8 to enter U4 horizontally.
                (straight,) = [
                    s
                    for s in bottom
                    for a, b in [sorted(segment_ends(s))]
                    if a[1] == b[1] and a[0] < left_edge < right_edge < b[0]
                ]
                y = values(straight, "start")[1]
                radius = values(straight, "width")[0] / 2
                lanes[net] = (y - radius, y + radius)
                assert y - radius - lower_edge >= 0.25
                if net == "ESP_RX":
                    assert right[1] == bridge[1]
                    self.assert_straight_top_trace(net, right, bridge)
                length = sum(math.dist(*segment_ends(t)) for t in bottom)
                assert length == pytest.approx(
                    shortest_45_length(left, right), abs=5e-08
                )
                assert self.multilayer_trace_length(
                    net, ("B.Cu", left), ("B.Cu", right)
                ) == pytest.approx(length, abs=5e-08)
        assert lanes["ESP_RX"][0] - lanes["ESP_TX"][1] >= 0.18

    def test_solenoid_switch_polarity_and_default_off_paths(self, subtests):
        assignments = self.project["net_settings"]["netclass_assignments"]
        assert "Load2A" in assignments.get("SOL_POS", [])
        expected = {
            "Q4": {
                "1": "V12",
                "2": "V12",
                "3": "V12",
                "4": "SOL_GATE",
                "5": "SOL_POS",
                "6": "SOL_POS",
                "7": "SOL_POS",
                "8": "SOL_POS",
            },
            "Q3": {"1": "SOL_ENABLE", "2": "GND", "3": "SOL_GATE_SINK"},
            "R19": {"1": "SOL_SAFE", "2": "SOL_ENABLE"},
            "R17": {"1": "SOL_ENABLE", "2": "GND"},
            "R22": {"1": "V12", "2": "SOL_GATE"},
            "R21": {"1": "SOL_GATE_SINK", "2": "SOL_GATE"},
            "D2": {"1": "SOL_POS", "2": "GND"},
            "J2": {"1": "SOL_POS", "2": "GND"},
            "R18": {"1": "SOL_POS", "2": "SOL_OUT_LED_A"},
            "D3": {"1": "GND", "2": "SOL_OUT_LED_A"},
        }
        for ref, pin_nets in expected.items():
            with subtests.test(ref=ref):
                actual = {
                    pad.number: pad.net
                    for pad in self.footprints[ref].pads
                    if pad.number
                }
                assert actual == pin_nets

    def test_solenoid_base_drive_enters_q3_from_r19_with_a_separate_bias_branch(self):
        drive = self.top_trace_contact("R19", "2")
        base = self.top_trace_contact("Q3", "1")
        pulldown = self.top_trace_contact("R17", "1")
        probe = self.pad_xy("TP7", "1")
        assert drive[1] == base[1]
        assert drive[0] > base[0] > self.footprints["Q3"].xy[0]
        assert pulldown[0] == base[0] and pulldown[1] < base[1]
        assert probe[1] == pulldown[1] and probe[0] > pulldown[0]
        for start, end in pairwise((drive, base, pulldown, probe)):
            self.assert_shortest_top_route(
                "SOL_ENABLE", start, end, min_width=0.18, max_length=2.5
            )
        assert not self.through_via_positions("SOL_ENABLE")

    def test_solenoid_emitter_returns_beside_the_base_to_the_paired_probes(self):
        emitter = self.top_trace_contact("Q3", "2")
        ground = self.top_trace_contact("R17", "2")
        base_probe = self.pad_xy("TP7", "1")
        ground_probe = self.pad_xy("TP8", "1")
        assert emitter[1] == self.top_trace_contact("Q3", "1")[1]
        assert emitter == self.pad_xy("Q3", "2")
        assert ground == self.pad_xy("R17", "2")
        assert emitter[1] > ground[1]
        assert ground_probe[1] == ground[1] == base_probe[1]
        assert ground[0] < base_probe[0] < ground_probe[0]
        assert ground_probe[0] - base_probe[0] == pytest.approx(2.54)
        (via,) = (
            p
            for p in self.through_via_positions("GND")
            if p[1] == ground[1] and 0 < ground[0] - p[0] < 1.5
        )
        for end in (emitter, via):
            self.assert_shortest_top_route(
                "GND", ground, end, min_width=0.30, max_length=2
            )
        (probe_via,) = (
            p
            for p in self.through_via_positions("GND")
            if p[0] == ground_probe[0] and 0 < p[1] - ground_probe[1] < 1.5
        )
        self.assert_shortest_top_route(
            "GND", ground_probe, probe_via, min_width=0.30, max_length=1.5
        )
        assert any(
            via in fill and probe_via in fill for fill in self.ground_fills["In1.Cu"]
        )

    def test_solenoid_collector_drives_q4_in_one_column_through_r21(self):
        collector = self.top_trace_contact("Q3", "3")
        sink = self.top_trace_contact("R21", "1")
        resistor = self.top_trace_contact("R21", "2")
        gate = self.top_trace_contact("Q4", "4")
        assert collector[0] == sink[0] == resistor[0] == gate[0]
        assert collector[1] < sink[1] < resistor[1] < gate[1]
        for net, start, end in (
            ("SOL_GATE_SINK", collector, sink),
            ("SOL_GATE", resistor, gate),
        ):
            self.assert_shortest_top_route(
                net, start, end, min_width=0.24, max_length=2
            )
            assert not self.through_via_positions(net)

        source = self.pad_xy("Q4", "3")
        for net, start, pin, width in (
            ("SOL_GATE", gate, "2", 0.24),
            ("V12", source, "1", 0.30),
        ):
            pullup = self.top_trace_contact("R22", pin)
            assert pullup[1] == start[1] and pullup[0] > start[0]
            self.assert_shortest_top_route(
                net, start, pullup, min_width=width, max_length=3.2
            )

    def test_solenoid_drain_bank_and_flyback_run_straight_to_j2(self):
        output = self.pad_xy("J2", "1")
        drains = sorted(self.pad_xy("Q4", pin) for pin in ("5", "6", "7", "8"))
        assert all(x == drains[0][0] for x, _ in drains)
        assert output[0] < drains[0][0] < self.footprints["Q4"].xy[0]
        nearest = min(drains, key=lambda pad: math.dist(output, pad))
        assert output[1] == nearest[1]
        self.assert_shortest_top_route(
            "SOL_POS", output, nearest, min_width=1.2, max_length=6.5
        )
        cathode = self.single_pad("D2", "1")
        landing = (output[0], cathode.xy[1])
        assert landing[1] < output[1] and cathode.edge_distance(landing) <= -0.6
        self.assert_shortest_top_route(
            "SOL_POS", output, landing, min_width=1.2, max_length=6
        )
        self.assert_shortest_top_route(
            "GND",
            self.pad_xy("D2", "2"),
            self.pad_xy("J2", "2"),
            min_width=1.2,
            max_length=12,
        )
        copper = self.segments["F.Cu", "SOL_POS"]
        wide = [s for s in copper if values(s, "width")[0] >= 0.85]
        for start, end in pairwise(drains):
            length = self.top_trace_length("SOL_POS", start, end, segments=wide)
            assert length == pytest.approx(math.dist(start, end))

    def test_solenoid_bypass_capacitors_share_a_short_12v_feed(self):
        source = self.pad_xy("Q4", "1")
        ceramic = self.pad_xy("C18", "1")
        bulk = self.pad_xy("C19", "1")
        length = self.top_trace_length("V12", source, bulk)
        assert length < 4.5
        assert length == pytest.approx(math.dist(source, bulk))
        assert length == pytest.approx(
            self.top_trace_length("V12", source, ceramic)
            + self.top_trace_length("V12", ceramic, bulk)
        )

    def test_solenoid_indicator_routing_and_silkscreen(self):
        flyback = self.pad_xy("D2", "1")
        feed, series = (self.pad_xy("R18", pin) for pin in ("1", "2"))
        cathode, anode = (self.pad_xy("D3", pin) for pin in ("1", "2"))
        output = self.pad_xy("J2", "1")
        assert flyback[1] == feed[1] == series[1]
        assert flyback[0] < feed[0] < series[0]
        assert series[0] == anode[0] == cathode[0]
        assert series[1] < anode[1] < cathode[1]
        assert cathode[0] > output[0] and math.dist(cathode, output) < 6
        self.assert_shortest_top_route(
            "SOL_POS", flyback, feed, min_width=0.4, max_length=4
        )
        self.assert_shortest_top_route(
            "SOL_OUT_LED_A", series, anode, min_width=0.25, max_length=2
        )
        ground = self.nearest_via("GND", cathode)
        assert math.dist(cathode, ground) < 1.5
        self.assert_straight_top_trace("GND", cathode, ground)
        assert in_fill(ground, self.ground_fills["In1.Cu"])
        (legend,) = (
            t
            for t in children(self.board.tree, "gr_text")
            if t[1] == "SOL" and values(t, "layer") == ["F.SilkS"]
        )
        x, y, _ = values(legend, "at")
        assert math.dist((x, y), self.footprints["D3"].xy) < 3

    def test_single_channel_buffers_share_enable_and_have_local_bypasses(
        self, subtests
    ):
        for ref, command, output, bypass in (
            ("U8", "DRV_DISABLE_CMD", "DRIVERS_DISABLE", "C21"),
            ("U6", "SOL_CMD", "SOL_SAFE", "C17"),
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

    def test_interlock_and_supervisor_bypasses_have_direct_plane_connections(
        self, subtests
    ):
        power_plane = self.power_planes["V3V3"]

        def via_position(net, pad, plane, axis):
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
            assert via[1 - axis] == pad[1 - axis]
            return via[axis]

        for chip, pin, cap in (
            ("U7", "5", "C20"),
            ("U2", "3", "C6"),
            ("U6", "5", "C17"),
        ):
            with subtests.test(chip=chip, cap=cap):
                vcc = self.top_trace_contact(chip, pin)
                supply = self.top_trace_contact(cap, "1")
                ground = self.top_trace_contact(cap, "2")
                axis = 0 if chip == "U2" else 1
                feed = via_position("V3V3", supply, power_plane, axis)
                assert feed == via_position(
                    "GND", ground, self.ground_fills["In1.Cu"], axis
                )
                assert supply[axis] == ground[axis]
                if chip == "U2":
                    # The supervisor faces left, with C6 between it and the plane feeds.
                    assert feed < supply[0] < vcc[0]
                    assert vcc[1] == supply[1] < ground[1]
                    self.assert_shortest_top_route(
                        "V3V3", vcc, supply, min_width=0.25, max_length=2.2
                    )
                    gnd = self.top_trace_contact(chip, "1")
                    assert gnd[1] == ground[1] and gnd[0] > ground[0]
                    self.assert_straight_top_trace("GND", gnd, ground)
                    continue

                assert supply[0] == vcc[0]
                self.assert_straight_top_trace("V3V3", vcc, supply)
                if chip == "U7":
                    assert vcc[1] < feed < supply[1]
                    pullup = self.pad_xy("R25", "1")
                    assert via_position("V3V3", pullup, power_plane, axis) > pullup[1]
                    assert math.isinf(self.top_trace_length("V3V3", pullup, supply))
                else:
                    assert supply[0] < ground[0]
                    assert vcc[1] < supply[1] < feed

    @pytest.mark.parametrize(
        "resistor_ref, chip_ref, axis", [("R23", "U7", 0), ("R20", "U6", 1)]
    )
    def test_pulldown_and_logic_chip_share_a_straight_ground_return(
        self, resistor_ref, chip_ref, axis
    ):
        resistor = self.top_trace_contact(resistor_ref, "2")
        chip = self.top_trace_contact(chip_ref, "3")
        fixed = 1 - axis
        assert resistor[fixed] == chip[fixed]
        (via,) = (
            at
            for at in self.through_via_positions("GND")
            if at[fixed] == resistor[fixed] and resistor[axis] < at[axis] < chip[axis]
        )
        assert in_fill(via, self.ground_fills["In1.Cu"])
        for pad in (resistor, chip):
            self.assert_straight_top_trace("GND", pad, via)

    def test_u8_ground_trace_reaches_its_via(self):
        pad = self.pad_xy("U8", "3")
        via = self.nearest_via("GND", pad)
        assert in_fill(via, self.ground_fills["In1.Cu"])
        assert pad[1] == via[1]
        self.assert_straight_top_trace("GND", pad, via)

    def test_reset_supervisor_connects_through_r3_to_enable_bus(self):
        supervisor = self.footprints["U2"]
        assert supervisor.xy == (116.91, 57.85)
        assert supervisor.angle % 360 == 180
        reset = self.pad_xy("U2", "2")
        sink, en = (self.pad_xy("R3", pin) for pin in ("1", "2"))
        assert reset[1] == sink[1] == en[1]
        assert reset[0] < sink[0] < en[0]
        self.assert_shortest_top_route(
            "RESET_SINK", reset, sink, min_width=0.18, max_length=1.5
        )
        switch = max(
            self.pad_contact(p)
            for p in self.footprints["SW1"].pads
            if p.net == "ESP_EN"
        )
        esp_en = self.pad_xy("U3", "3")
        # SW1 runs horizontally into the vertical trace from R3.
        tee = (en[0], switch[1])
        assert switch[0] < tee[0] < esp_en[0]
        assert esp_en[1] < tee[1] < en[1]
        for start, end, limit in (
            (en, tee, 2.2),
            (switch, tee, 1.8),
            (tee, esp_en, 5.2),
        ):
            self.assert_shortest_top_route(
                "ESP_EN", start, end, min_width=0.18, max_length=limit
            )

    def test_actuator_reset_and_default_bias(self):
        # U6 and U8 stay high-impedance until ESP_EN and ACTUATOR_ARM are high.
        gate = self.footprints["U7"]
        assert gate.fields["MPN"] == "SN74LVC1G132DBVR"
        assert {p.number: p.net for p in gate.pads} == {
            "1": "ESP_EN",
            "2": "ACTUATOR_ARM",
            "3": "GND",
            "4": "ACT_OE_N",
            "5": "V3V3",
        }
        for ref, first, second in (
            ("R4", "V3V3", "ESP_EN"),
            ("R20", "SOL_CMD", "GND"),
            ("R23", "ACTUATOR_ARM", "GND"),
            ("R24", "V3V3", "DRV_DISABLE_CMD"),
            ("R25", "V3V3", "ACT_OE_N"),
            ("R35", "V3V3", "DRIVERS_DISABLE"),
        ):
            self.assert_passive(ref, "10k", first, second)
        assert self.footprints["R17"].fields["Value"] == "47k"
        for driver in ("U9", "U10"):
            assert self.single_pad(driver, "2").net == "DRIVERS_DISABLE"

    def test_esp32_local_decoupling(self):
        supply = self.pad_xy("U3", "2")
        for ref, value, limit in (("C8", "22u / 10V", 4), ("C9", "100n / 50V", 2)):
            self.assert_passive(ref, value, "V3V3", "GND")
            assert self.top_trace_length("V3V3", supply, self.pad_xy(ref, "1")) < limit
            ground = self.pad_xy(ref, "2")
            via = self.nearest_via("GND", ground)
            assert self.top_trace_length("GND", ground, via) < 2
            assert in_fill(via, self.ground_fills["In1.Cu"])

    def test_reset_pullup_and_capacitor_share_the_enable_trace(self):
        assert self.footprints["C7"].fields["Value"] == "1u / 16V"
        pullup = self.top_trace_contact("R4", "2")
        capacitor = self.top_trace_contact("C7", "1")
        enable = self.pad_xy("U3", "3")
        assert pullup[1] == capacitor[1] == enable[1]
        assert pullup[0] < capacitor[0] < enable[0]
        self.assert_straight_top_trace("ESP_EN", pullup, capacitor)
        self.assert_straight_top_trace("ESP_EN", capacitor, enable)
        probe = self.pad_xy("TP3", "1")
        midpoint = ((pullup[0] + capacitor[0]) / 2, pullup[1])
        assert probe[0] == midpoint[0]
        self.assert_straight_top_trace("ESP_EN", midpoint, probe)

        for ref, pin, net, plane in (
            ("R4", "1", "V3V3", self.power_planes["V3V3"]),
            ("C7", "2", "GND", self.ground_fills["In1.Cu"]),
        ):
            pad = self.pad_xy(ref, pin)
            via = self.nearest_via(net, pad)
            assert pad[0] == via[0] and 0 < via[1] - pad[1] < 1.2
            self.assert_straight_top_trace(net, pad, via)
            assert in_fill(via, plane)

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
        for net, gpio_pin, bias_pad, buffer, limit in (
            ("DRV_DISABLE_CMD", "16", ("R24", "2"), "U8", 7.5),
            ("SOL_CMD", "8", ("R20", "1"), "U6", 16.0),
        ):
            with subtests.test(net=net):
                source = self.top_trace_contact("U3", gpio_pin)
                bias = self.top_trace_contact(*bias_pad)
                input_pin = self.top_trace_contact(buffer, "2")
                length = self.top_trace_length(net, source, input_pin)
                assert length < limit
                assert length == pytest.approx(
                    self.top_trace_length(net, source, bias)
                    + self.top_trace_length(net, bias, input_pin),
                    abs=5e-08,
                )
                if net == "DRV_DISABLE_CMD":
                    self.assert_straight_top_trace(net, bias, input_pin)
                    assert length == pytest.approx(
                        shortest_45_length(source, input_pin)
                    )
                else:
                    (bend,) = (
                        b if a == input_pin else a
                        for a, b in map(segment_ends, self.segments["F.Cu", net])
                        if input_pin in (a, b)
                    )
                    assert bias[0] == bend[0]
                    assert bias[1] < bend[1] < input_pin[1]
                    assert bend[0] - input_pin[0] == pytest.approx(
                        input_pin[1] - bend[1]
                    )
                    self.assert_straight_top_trace(net, bias, bend)

    def test_solenoid_buffer_routes_straight_up_through_r19(self):
        source = self.top_trace_contact("U6", "4")
        load = self.pad_xy("R19", "1")
        drive = self.pad_xy("R19", "2")
        assert source[0] == load[0] == drive[0]
        assert drive[1] < load[1] < source[1]
        self.assert_shortest_top_route(
            "SOL_SAFE", source, load, min_width=0.18, max_length=3
        )

    def test_actuator_enable_has_a_horizontal_trace_with_short_pad_connections(self):
        net = "ACT_OE_N"
        pullup = self.pad_xy("R25", "2")
        ends = [segment_ends(s) for s in self.segments["F.Cu", net]]
        bus_start = self.top_trace_contact("U6", "1")
        assert bus_start[1] == pullup[1]
        junctions = [bus_start, pullup]
        for ref, pin in (("TP10", "1"), ("U7", "4"), ("U8", "1")):
            contact = self.top_trace_contact(ref, pin)
            (junction,) = (
                b if a == contact else a for a, b in ends if contact in (a, b)
            )
            assert junction[1] == pullup[1], ref
            assert math.dist(junction, contact) <= 0.75, ref
            junctions.append(junction)
        assert min(junctions) == bus_start
        for start, end in pairwise(sorted(junctions)):
            self.assert_straight_top_trace(net, start, end)

    def test_x_motor_routes_are_visible_beside_the_solenoid_buffer(self):
        pad_right = max(
            pad.bounds(pad.size)[2]
            for ref in ("R20", "U6", "C17")
            for pad in self.footprints[ref].pads
        )
        pad_left = min(pad.bounds(pad.size)[0] for pad in self.footprints["R23"].pads)
        enable_y = self.pad_xy("R25", "2")[1]
        horizontal_spans = [
            sorted((a[0], b[0]))
            for a, b in map(segment_ends, self.segments["F.Cu", "ACT_OE_N"])
            if a[1] == b[1] == enable_y
        ]
        for net in ("X_DIR", "X_STEP"):
            (run,) = (
                s
                for s in self.segments["B.Cu", net]
                if values(s, "start")[0] == values(s, "end")[0]
            )
            (x, top), (_, bottom) = sorted(segment_ends(run))
            half_width = values(run, "width")[0] / 2
            assert top < enable_y < bottom
            assert any(left < x < right for left, right in horizontal_spans)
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

        usb_contacts = [self.pad_xy("J1", pin) for pin in ("A6", "A7", "B6", "B7")]
        regions = self.ground_fills["In2.Cu"]
        assigned = set()
        for name, points in (
            ("J1 and U5", usb_contacts + [self.pad_xy("U5", "5")]),
            ("U3 and U9", thermal_lands("U3") + thermal_lands("U9")),
            ("U10", thermal_lands("U10")),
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
        regions = self.power_planes["V3V3"]
        assert len(regions) == 1, "3.3 V must be continuous on L3"
        power_vias = self.through_via_positions("V3V3")
        output = self.pad_xy("C4", "1")
        nearby = [at for at in power_vias if math.dist(at, output) < 2]
        assert len(nearby) == 2, "C4 needs two local 3.3 V plane feeds"
        for at in nearby:
            assert self.top_trace_length("V3V3", output, at) < 2
            self.assert_straight_top_trace("V3V3", (at[0], output[1]), at)
        # Keep the U10 feeds beside C31 / VCC_IO and the MS2 address pin.
        assert {(152.075, 80.275), (153.3, 84.5)} <= power_vias
        for at in power_vias:
            with subtests.test(at=at):
                assert in_fill(at, regions)

    def test_y_dir_has_ground_beyond_both_edges_at_the_bend(self):
        tracks = self.segments["B.Cu", "Y_DIR"]
        first, second = map(segment_ends, tracks)
        (corner,) = set(first).intersection(second)
        points = [
            point
            for track in tracks
            for point in track_samples(track, margin=0.50)
            if math.dist(point, corner) <= 3.5
        ]
        assert points
        for point in points:
            assert in_fill(point, self.ground_fills["In2.Cu"]), point

    def test_l3_supply_passages_into_motor_drivers(self):
        for net, start, end, width in (
            # Keep the 12 V approaches to C23 and C30 clear of the 3.3 V pour.
            ("V12", (120.50, 79.75), (122.60, 79.75), 1.0),
            ("V12", (141.30, 78.90), (141.55, 78.90), 3.0),
            # R36's ground via must clear the diagonal feed below Y_DIR.
            ("V3V3", (146.80, 78.79), (147.95, 79.94), 0.80),
            ("V3V3", (149.42, 80.756), (149.58, 80.756), 1.05),
        ):
            supply = self.power_planes[net]
            for at in copper_strip_samples(start, end, width):
                assert in_fill(at, supply), (net, at)

    def test_l3_3v3_feed_across_the_north_edge_keeps_its_width(self):
        supply = self.power_planes["V3V3"]
        # D1's return clears L3 beyond the USB supply pads. Check all copper
        # outside that single antipad, including the passage directly below it.
        led_via = self.nearest_via("GND", self.pad_xy("D1", "1"))
        radius = via_plane_clearance_radius(self.vias[led_via], "In2.Cu") + 0.02
        assert led_via[0] - radius > 160.75
        assert led_via[1] + radius < 51.75
        for point in rim_samples(led_via, (2 * radius, 2 * radius)):
            assert in_fill(point, supply), point
        # Probe the filled copper from the ESP32 across to the USB side.
        # Connectivity alone also accepts the former 0.49 mm neck.
        for start_x, end_x, width in ((125, 149, 3.3), (149, 162, 4.0)):
            rows = math.ceil(width / 0.25)
            for column in range(4 * (end_x - start_x) + 1):
                x = start_x + column / 4
                for row in range(rows + 1):
                    at = (x, 50.51 + width * row / rows)
                    if math.dist(at, led_via) <= radius:
                        continue
                    assert in_fill(at, supply), at

    def test_buck_switch_and_output_capacitors_have_straight_power_paths(
        self, subtests
    ):
        for net, source, dest, axis, width in (
            ("BUCK_SW", ("U1", "2"), ("L1", "1"), 1, 0.55),
            ("V3V3", ("L1", "2"), ("C3", "1"), 0, 1.0),
            ("V3V3", ("C3", "1"), ("C4", "1"), 1, 1.0),
        ):
            with subtests.test(source=source, dest=dest):
                a, b = (self.pad_xy(ref, pin) for ref, pin in (source, dest))
                assert a[axis] == pytest.approx(b[axis], abs=5e-08)
                if source == ("L1", "2"):
                    # Measure the exposed run between the FXL0630 land and C3.
                    l1 = self.single_pad("L1", "2")
                    c3 = self.single_pad("C3", "1")
                    assert c3.bounds(c3.size)[1] - l1.bounds(l1.size)[3] <= 2.25
                    assert math.dist(a, b) <= 4.5
                else:
                    assert math.dist(a, b) <= 4
                self.assert_straight_top_trace(net, a, b, min_width=width)

    def test_buck_input_and_capacitor_ground_row_are_straight(self):
        vin = self.pad_xy("U1", "3")
        input_cap = self.top_trace_contact("C5", "1")
        assert vin[0] == input_cap[0]
        self.assert_straight_top_trace("V12", vin, input_cap)

        ground = self.single_pad("C5", "2")
        row = self.pad_xy("C4", "2")[1]
        landing = ground.xy[0], row
        assert ground.edge_distance(landing) <= -0.30  # Full 0.60 mm strap lands on C5.
        for start, end in pairwise(
            [self.pad_xy("C3", "2"), self.pad_xy("C4", "2"), landing]
        ):
            assert start[1] == end[1]
            self.assert_straight_top_trace("GND", start, end)

    def test_bootstrap_capacitor_has_a_straight_branch_to_the_switch_trace(self):
        switch = self.pad_xy("U1", "2")
        cap = self.top_trace_contact("C1", "2")
        assert cap[0] == self.pad_xy("C1", "2")[0]
        tee = (cap[0], switch[1])
        assert 0 < switch[0] - tee[0] < 1.0
        assert any(
            set(segment_ends(track)) == {cap, tee} and values(track, "width")[0] >= 0.30
            for track in self.segments["F.Cu", "BUCK_SW"]
        )
        self.assert_straight_top_trace("BUCK_SW", tee, switch)
        assert self.top_trace_length("BUCK_SW", cap, switch) < 3.5

        cap_boot = self.top_trace_contact("C1", "1")
        pin_boot = self.top_trace_contact("U1", "6")
        self.assert_straight_top_trace("BUCK_BST", cap_boot, pin_boot)
        assert math.dist(cap_boot, pin_boot) < 2.5

    def test_buck_feedback_setpoint_voltage_margins_and_feedforward_zero(self):
        upper, lower, cap = (
            self.footprints[ref].fields["Value"] for ref in ("R2", "R1", "C2")
        )
        assert upper.endswith("k") and lower.endswith("k")
        assert cap.endswith("p / 50V")
        upper_k, lower_k = float(upper[:-1]), float(lower[:-1])
        cap_pf = float(cap.removesuffix("p / 50V"))
        ratio = upper_k / lower_k
        assert 0.596 * (1 + ratio) == pytest.approx(3.386, abs=0.001)
        # TPS54302 feedback limits and independent ±0.1% divider tolerances.
        v_min = 0.581 * (1 + ratio * 0.999 / 1.001)
        v_max = 0.611 * (1 + ratio * 1.001 / 0.999)
        reset_release_max = 3.08 * 1.02 * 1.015
        assert v_min - reset_release_max > 0.100
        assert 3.6 - v_max > 0.100
        zero_khz = 1e6 / (2 * math.pi * upper_k * cap_pf)
        assert zero_khz == pytest.approx(32.9, abs=0.05)

    def test_buck_feedback_senses_c4_and_returns_at_u1_on_top(self, subtests):
        inductor = self.footprints["L1"]
        assert pad_center(inductor, "2")[0] < pad_center(inductor, "1")[0]
        fb = self.single_pad("U1", "4").net
        fb_row = [
            self.pad_xy(ref, pin)
            for ref, pin in (("U1", "4"), ("R1", "1"), ("R2", "2"), ("C2", "2"))
        ]
        for a, b in pairwise(fb_row):
            assert a[1] == pytest.approx(b[1], abs=5e-08)
            assert a[0] < b[0]
            assert self.top_trace_length(fb, a, b) == pytest.approx(
                b[0] - a[0], abs=5e-08
            )
        for net, start, end, max_length in (
            ("V3V3", self.pad_xy("C4", "1"), self.pad_xy("R2", "1"), 12),
            (fb, self.pad_xy("U1", "4"), self.pad_xy("R2", "2"), 6),
            (fb, self.pad_xy("U1", "4"), self.pad_xy("C2", "2"), 8),
            (fb, self.pad_xy("U1", "4"), self.pad_xy("R1", "1"), 3),
            ("GND", self.pad_xy("R1", "2"), self.pad_xy("U1", "1"), 8),
        ):
            with subtests.test(net=net, start=start, end=end):
                length = self.top_trace_length(net, start, end)
                assert length < max_length
        assert self.segments["F.Cu", fb]
        assert not self.through_via_positions(fb)
        assert not in_fill(self.pad_xy("R1", "2"), self.ground_fills["F.Cu"])
        for track in self.segments["F.Cu", fb]:
            for point in track_samples(track):
                assert in_fill(point, self.ground_fills["In1.Cu"]), point

    def test_buck_ddc_lands_keep_mask_clear_of_via_drills(self):
        regulator = self.footprints["U1"]
        (margin,) = values(self.footprint_nodes["U1"], "solder_mask_margin")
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
            ("5", "C15", 3.6),
            ("6", "C13", 3.6),
            ("7", "C14", 3.6),
            ("7", "C12", 6.0),
        ):
            start = pad_center(bridge, pin)
            end = self.pad_xy(cap, "1")
            assert self.top_trace_length(net, start, end) < limit, cap
        supply = self.power_planes[net]
        feed = pad_center(bridge, "7")
        first_cap = self.pad_xy("C13", "1")
        (via,) = [
            at
            for at in self.through_via_positions(net)
            if feed[0] < at[0] < first_cap[0] and at[1] == feed[1]
        ]
        assert in_fill(via, supply)
        self.assert_straight_top_trace(net, feed, via)
        self.assert_straight_top_trace(net, via, first_cap)
        # The feed passes the two 100 nF pads before turning toward the 4.7 µF bank.
        previous = feed
        for ref in ("C13", "C14"):
            pad = self.pad_xy(ref, "1")
            assert pad[1] == previous[1], ref
            assert self.top_trace_length(net, previous, pad) == pytest.approx(
                pad[0] - previous[0], abs=5e-08
            ), ref
            previous = pad
        first_bulk = self.pad_xy("C12", "1")
        assert self.top_trace_length(net, previous, first_bulk) == pytest.approx(
            shortest_45_length(previous, first_bulk), abs=5e-08
        )
        for pin, rail_net in (("1", net), ("2", "GND")):
            pads = [self.pad_xy(ref, pin) for ref in ("C12", "C11", "C10")]
            for first, second in pairwise(pads):
                assert first[0] == second[0]
                assert self.top_trace_length(rail_net, first, second) == pytest.approx(
                    math.dist(first, second), abs=5e-08
                )
        assert any(
            in_fill(at, supply) and self.top_trace_length(net, feed, at) < 3.0
            for at in self.through_via_positions(net)
        )

    def test_jlc_mask_clearance_rules(self):
        settings = self.project["board"]["design_settings"]
        assert settings["rules"]["solder_mask_to_copper_clearance"] >= 0.09
        assert settings["rule_severities"]["solder_mask_bridge"] == "error"

    def test_cp2102n_qfn24_land_pattern_and_mask_expansion(self):
        chip = self.footprints["U4"]
        margin = 0.02
        for node in (self.footprint_nodes["U4"], self.library_footprint("U4")):
            assert values(node, "solder_mask_margin") == [margin]
            assert not any(
                children(pad, "solder_mask_margin") for pad in children(node, "pad")
            )
        leads = [p for p in chip.pads if p.number and p.number != "25"]
        assert len(leads) == 24
        for pad in leads:
            assert sorted(pad.size) == [0.3, 0.85]
            assert pad.on_layer("F.Paste")
        center = next(p for p in chip.pads if p.number == "25")
        assert center.size == (2.55, 2.55)
        assert not center.on_layer("F.Paste")
        # The mask expands radially from each rectangular land, including corners.
        lands = [*leads, center]
        for pad in lands:
            assert pad.shape == "rect" and pad.on_layer("F.Mask")
        boxes = [(pad, pad.bounds(pad.size)) for pad in lands]
        for (a, _), (b, box) in combinations(boxes, 2):
            gap = a.edge_distance(nearest_point(box, *a.xy))
            assert gap - 2 * margin >= 0.10, (a.number, b.number)
        windows = [p for p in chip.pads if not p.number and p.on_layer("F.Paste")]
        assert len(windows) == 4
        assert {p.size for p in windows} == {(0.9, 0.9)}
        assert {
            tuple(round(a - b, 2) for (a, b) in zip(p.xy, center.xy, strict=True))
            for p in windows
        } == {(x, y) for x in (-0.6, 0.6) for y in (-0.6, 0.6)}

    @pytest.mark.parametrize(
        ("driver", "output", "vs1", "vs2", "filter_cap"),
        [
            ("U9", "X_5VOUT", "C23", "C26", "C25"),
            ("U10", "Y_5VOUT", "C30", "C33", "C32"),
        ],
    )
    def test_driver_supply_filtering(self, driver, output, vs1, vs2, filter_cap):
        # TMC2209 §21.3. Keep the VS ceramics local and each 5VOUT isolated.
        for pin, ref, net, value in (
            ("22", vs1, "V12", "100n / 50V"),
            ("28", vs2, "V12", "100n / 50V"),
            ("8", filter_cap, output, "4.7u / 25V"),
        ):
            assert self.single_pad(driver, pin).net == net
            self.assert_passive(ref, value, net, "GND")
            start, end = self.pad_xy(driver, pin), self.pad_xy(ref, "1")
            assert self.top_trace_length(net, start, end) < 3.5
        assert not self.through_vias[output]
        assert {
            (part.ref, p.number)
            for part in self.board.footprints
            for p in part.pads
            if p.net == output
        } == {(driver, "8"), (filter_cap, "1")}
        # The return crosses grounded MS2 and continues into the exposed pad.
        ground = self.pad_xy(filter_cap, "2")
        exposed = next(
            p
            for p in self.footprints[driver].pads
            if p.number == "29" and p.size == (3.7, 3.7)
        )
        assert exposed.net == "GND"
        assert any(
            exposed.edge_distance(end) < 0
            and self.top_trace_length("GND", ground, end, min_width=0.35) < 3
            for segment in self.segments["F.Cu", "GND"]
            for end in segment_ends(segment)
        )

    @pytest.mark.parametrize(("driver", "bypass"), [("U9", "C24"), ("U10", "C31")])
    def test_driver_takes_power_between_pin_and_bypass_capacitor(self, driver, bypass):
        net = "V3V3"
        regions = self.power_planes[net]
        feeds = [at for at in self.through_via_positions(net) if in_fill(at, regions)]
        start = self.pad_xy(driver, "15")
        end = self.pad_xy(bypass, "1")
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

    @pytest.mark.parametrize(("driver", "cap"), [("U9", "C28"), ("U10", "C35")])
    def test_charge_pump_capacitor_has_one_direct_12v_feed(self, driver, cap):
        vcp = self.single_pad(driver, "6").net
        assert {p.number: p.net for p in self.footprints[cap].pads} == {
            "1": vcp,
            "2": "V12",
        }
        supply = self.pad_xy(cap, "2")
        (feed,) = [
            via
            for via in self.through_via_positions("V12")
            if math.isfinite(self.top_trace_length("V12", supply, via))
        ]
        assert feed[1] == supply[1]
        self.assert_straight_top_trace("V12", supply, feed)

    def test_motor_uart_passes_between_u8_pad_rows_on_top(self):
        net = "TMC_BUS"
        assert not self.through_via_positions(net)
        assert not self.segments["B.Cu", net]
        source = self.pad_xy("R34", "2")
        assert self.footprints["R34"].fields["Value"] == "1k"
        assert {p.number: p.net for p in self.footprints["R34"].pads} == {
            "1": "TMC_TX",
            "2": net,
        }
        for ref, pin in (("U3", "27"), ("U9", "14"), ("U10", "14")):
            assert any(
                p.number == pin and p.net == net for p in self.footprints[ref].pads
            )
            assert math.isfinite(
                self.top_trace_length(net, source, self.top_trace_contact(ref, pin))
            ), ref
        endpoints = Counter(
            point for s in self.segments["F.Cu", net] for point in segment_ends(s)
        )
        (branch,) = [point for point, count in endpoints.items() if count == 3]
        horizontal = [
            other[0]
            for s in self.segments["F.Cu", net]
            if branch in segment_ends(s)
            for other in segment_ends(s)
            if other != branch and other[1] == branch[1]
        ]
        assert branch[1] == source[1]
        assert len(horizontal) == 2 and min(horizontal) < branch[0] < max(horizontal)
        assert self.top_trace_length(net, branch, self.pad_xy("U10", "14")) < 17.0

        u8 = self.footprints["U8"]
        left, lower = pad_center(u8, "4")
        right, upper = pad_center(u8, "1")
        assert upper < source[1]
        assert source[1] < lower
        for track in self.segments["F.Cu", net]:
            (ax, ay), (bx, by) = segment_ends(track)
            if ay == by == source[1] and min(ax, bx) < left and max(ax, bx) > right:
                break
        else:
            pytest.fail("The UART must cross both U8 pad columns between the rows")

    def test_power_led_has_matching_straight_plane_connections(self):
        resistor = self.pad_xy("R11", "1")
        led = self.pad_xy("D1", "1")
        feed = self.nearest_via("V3V3", resistor)
        ground = self.nearest_via("GND", led)
        assert in_fill(feed, self.power_planes["V3V3"])
        assert in_fill(ground, self.ground_fills["In1.Cu"])
        assert feed[1] == resistor[1] == led[1] == ground[1]
        length = resistor[0] - feed[0]
        assert 0 < length < 1.0
        assert ground[0] - led[0] == pytest.approx(length)
        self.assert_straight_top_trace("V3V3", resistor, feed)
        self.assert_straight_top_trace("GND", led, ground)

    def test_12v_feed_vias_share_the_input_bulk_capacitor_plane(self):
        bulk = self.pad_xy("C22", "1")
        regions = self.power_planes["V12"]
        assert len(regions) == 1, "12 V must be continuous on L3"
        supply = [region for region in regions if bulk in region]
        assert len(supply) == 1, "C22.1 must land on the L3 12 V plane"
        for at in self.through_via_positions("V12"):
            assert in_fill(at, supply), f"Isolated L3 12 V feed at {at}"
        for ref in ("C29", "C36"):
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
            pad.net: pad for ref in ("J4", "J5") for pad in self.footprints[ref].pads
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
        for connector, pin in (("J4", "1"), ("J4", "4"), ("J5", "4")):
            with subtests.test(connector=connector, pin=pin):
                pad = self.single_pad(connector, pin)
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
        for connector in ("J4", "J5"):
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

    def test_input_tvs_has_paired_straight_plane_connections(self):
        for pin, net in (("1", "V12"), ("2", "GND")):
            x, y = self.pad_xy("D7", pin)
            feeds = [
                via
                for via in self.through_via_positions(net)
                if abs(via[0] - x) < 2 and abs(via[1] - y) < 1
            ]
            assert len(feeds) == 2
            assert feeds[0][0] == feeds[1][0]
            for via in feeds:
                self.assert_shortest_top_route(
                    net, (x, via[1]), via, min_width=0.8, max_length=2
                )

    def test_input_tvs_has_two_local_returns_to_input_ground(self):
        bulk = self.pad_xy("C22", "2")
        jack = self.pad_xy("J3", "2")
        anode = self.pad_xy("D7", "2")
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
        assert len(direct) >= 2, "D7 needs two short, wide returns to L2"

    def test_usb_c_breakout_vias_and_ground_returns(self):
        fills = self.ground_fills
        u5_ground = self.pad_xy("U5", "3")
        (usb_region,) = [region for region in fills["In2.Cu"] if u5_ground in region]
        nearest = set()
        for pin in ("3", "8"):
            start = self.pad_xy("U5", pin)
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
        shell = [p for p in self.footprints["J1"].pads if p.number == "SH"]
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
