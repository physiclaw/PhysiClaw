"""PCW-MC-C3 module, interfaces, power distribution and service access."""

from collections import defaultdict
from itertools import combinations, pairwise, product
from math import dist

import pytest
from shapely import LineString, Point, Polygon, box, get_parts, line_merge, union_all

from pcb.build import ROOT
from pcb.tools.board_data import fitted_parts
from pcb.tools.inspection_views import (
    C3_RAIL_WINDOWS,
    C3_TOP_RAIL,
    board_bounds,
    board_edges,
    component_boxes,
)
from pcb.tools.kicad_board import children, point_value, values
from tests.pcb.r5_planes import (
    PHASES,
    check_5vout,
    check_motor_feed,
    filled_copper,
    via_lands,
)


@pytest.fixture(scope="module")
def c3(load_board):
    return load_board("PCW-MC-C3")


@pytest.fixture(scope="module")
def vias(c3):
    return via_lands(c3)


@pytest.fixture(scope="module")
def bodies(c3):
    bounds = component_boxes(c3, (0, 0, 0, 0))
    return {ref: box(*bounds[ref]) for ref in fitted_parts(c3)}


def pins(part, *, normalize_nc=False):
    """Retain repeated pad numbers, including the connector shell tabs."""
    return sorted(
        (p.number, "" if normalize_nc and p.net.startswith("unconnected-") else p.net)
        for p in part.pads
        if p.number
    )


def test_s3_interfaces_and_actuators(c3, load_board):
    """Keep the S3 harness pinout, protection, drivers and gating logic."""
    s3 = load_board("PCW-MC-S3")

    for c3_ref, s3_ref in (
        ("J1", "J1"),
        ("J2", "J3"),
        ("J3", "J2"),
        ("J4", "J4"),
        ("J5", "J5"),
        ("F1", "F1"),
        ("D5", "D6"),
        ("D6", "D4"),
        ("D7", "D5"),
        ("Q2", "Q3"),
        ("Q3", "Q4"),
        ("Q4", "Q2"),
        ("U2", "U1"),
        ("U4", "U2"),
        ("U5", "U5"),
        ("U6", "U7"),
        ("U7", "U6"),
        ("U8", "U8"),
        ("U9", "U9"),
    ):
        a, b = c3.by_ref[c3_ref], s3.by_ref[s3_ref]
        assert a.fields["MPN"] == b.fields["MPN"], c3_ref
        assert pins(a, normalize_nc=True) == pins(b, normalize_nc=True), c3_ref


def test_r5_circuit_and_connector_faces(c3, load_board):
    """R5's external crystal, RF filter and MCU bypass network move inside U3."""
    r5 = load_board("PCW-MC-R5")
    original, actual = fitted_parts(r5), fitted_parts(c3)
    omitted = {"L2", "L3", "Y1", *(f"C{i}" for i in range(11, 20))}
    smaller = {"R5", "R12", "R13", "R23", "R24", "R25", "R26"}

    assert len(original) - len(omitted) == len(actual) == 95
    # Each row lists the R5 references in C3 order, starting at number 1.
    r5_order = {
        "C": (
            "1 3 2 4 5 6 8 7 9 10 20 21 22 23 24 25 26 "
            "27 28 29 31 32 33 30 34 35 36 37 38 39 40"
        ),
        "D": "2 1 4 5 3 6 7",
        "R": (
            "1 2 5 4 6 7 10 11 12 13 14 15 16 17 8 9 3 18 29 28 "
            "19 20 21 22 23 24 25 26 27 30 31 32 33 34 35 36"
        ),
    }
    renamed = {
        f"{prefix}{old}": f"{prefix}{new}"
        for prefix, order in r5_order.items()
        for new, old in enumerate(order.split(), 1)
    }
    retained = original.keys() - omitted - {"U3"}
    assert {renamed.get(ref, ref) for ref in retained} == actual.keys() - {"U3"}
    for ref in retained:
        new = renamed.get(ref, ref)
        a, b = original[ref], actual[new]
        assert a.fields["Value"] == b.fields["Value"], ref
        if ref == "U5":
            # Match the S3 order of the interchangeable Schmitt NAND inputs.
            assert b.fields["MPN"] == "SN74LVC1G132DBVR"
            inputs = dict(pins(a))
            assert inputs == {
                "1": "ESP_EN",
                "2": "ACTUATOR_ARM",
                "3": "GND",
                "4": "ACT_OE_N",
                "5": "V3V3",
            }
            inputs["1"], inputs["2"] = inputs["2"], inputs["1"]
            assert dict(pins(b)) == inputs
        else:
            assert pins(a) == pins(b), ref
        if ref in smaller:
            assert b.fields["LCSC"] == "C25744" and b.fields["Value"] == "10k"
        else:
            assert a.fields["LCSC"] == b.fields["LCSC"] and a.land == b.land
        if ref.startswith("J"):
            assert (a.xy, a.angle, a.pads) == (b.xy, b.angle, b.pads)
    for ref in ("H1", "H2", "H3", "H4"):
        assert c3.by_ref[ref].xy == r5.by_ref[ref].xy


def test_r5_silkscreen(c3, load_board):
    """Preserve the R5 winding brackets, polarity marks and crab at full size."""
    r5 = load_board("PCW-MC-R5")

    def marks(board):
        return sorted(
            (values(t, "layer"), values(t, "start"), values(t, "end"))
            for t in children(board.tree, "gr_line")
            if values(t, "layer")[0].endswith(".SilkS")
        )

    def crab(board):
        polygons = [
            [tuple(p[1:]) for p in values(t, "pts")]
            for t in children(board.tree, "gr_poly")
            if values(t, "layer") == ["B.SilkS"]
        ]
        # Allow a common translation to clear the C3 via pattern.
        x0, y0 = min(p for shape in polygons for p in shape)
        return sorted(
            [(round(x - x0, 6), round(y - y0, 6)) for x, y in shape]
            for shape in polygons
        )

    assert marks(c3) == marks(r5)
    assert crab(c3) == crab(r5)
    labels = [t[1] for t in children(c3.tree, "gr_text")]
    original = [t[1] for t in children(r5.tree, "gr_text")]
    # The UART probe has its own ground in addition to the two local pairs.
    original.append("GND")
    assert sorted(labels) == sorted(
        {"PCW-MC-R5": "PCW-MC-C3", "EN": "BOOT"}.get(t, t) for t in original
    )


def test_module_pins(c3):
    """ESP32-C3-MINI-1 v2.3 table 3-1, including the reserved flash pins."""
    module = c3.by_ref["U3"]
    assert module.fields["MPN"] == "ESP32-C3-MINI-1-N4"
    assert module.land == "Physiclaw:RF_Module_ESP32-C3-MINI-1"
    pins = {int(p.number): p.net for p in module.pads if p.number}
    nc = {4, 7, 9, 10, 15, 17, 24, 25, 28, 29, 32, 33, 34, 35}
    assert {n for n, net in pins.items() if net.startswith("unconnected-")} == nc
    assert {n: net for n, net in pins.items() if n not in nc} == {
        **dict.fromkeys([1, 2, 11, 14, *range(36, 54)], "GND"),
        3: "V3V3",
        5: "DRV_DISABLE_CMD",
        6: "SOL_CMD",
        8: "ESP_EN",
        12: "ACTUATOR_ARM",
        13: "X_DIR",
        16: "X_STEP",
        18: "TMC_TX",
        19: "Y_DIR",
        20: "TMC_BUS",
        21: "Y_STEP",
        22: "STATUS_ALARM_N",
        23: "BOOT_N",
        26: "USB_DM",
        27: "USB_DP",
        30: "STATUS_IDLE_N",
        31: "USB_PRESENT_N",
    }
    for ref, signal, rail in (
        ("R6", "BOOT_N", "V3V3"),
        ("R28", "DRV_DISABLE_CMD", "V3V3"),
        ("R19", "STATUS_ALARM_N", "V3V3"),
        ("R25", "ACTUATOR_ARM", "GND"),
        ("R31", "X_STEP", "GND"),
        ("R34", "Y_STEP", "GND"),
        ("R27", "SOL_CMD", "GND"),
        ("R29", "DRIVERS_DISABLE", "V3V3"),
        ("R21", "SOL_ENABLE", "GND"),
        ("R26", "ACT_OE_N", "V3V3"),
    ):
        part = c3.by_ref[ref]
        assert part.fields["Value"] == "10k"
        assert {p.net for p in part.pads} == {rail, signal}


def test_firmware_pin_table(c3):
    """Check every documented GPIO against the assembled module pad and net."""
    doc = (ROOT / c3.name / "README.md").read_text(encoding="utf-8")
    table = doc.split("| GPIO | U3 pad | Net |")[1].split("\n\n")[0]
    rows = [line.split("|")[1:4] for line in table.splitlines()[2:]]
    module = next(node for node, fp in c3.footprint_items() if fp.ref == "U3")
    functions = {
        p[1]: values(p, "pinfunction", [""])[0] for p in children(module, "pad")
    }
    nets = {p.number: p.net for p in c3.by_ref["U3"].pads}
    assert len(rows) == 15
    assert {int(row[0]) for row in rows} == {*range(11), *range(18, 22)}
    for row in rows:
        gpio, pad, net = (cell.strip() for cell in row)
        assert functions[pad] == {"18": "USB_D-", "19": "USB_D+"}.get(gpio, f"IO{gpio}")
        assert nets[pad] == net


def test_panel_windows(c3, bodies):
    """Clear the three overhangs before placement and leave continuous rails."""
    x, y, width, height = board_bounds(board_edges(c3))
    pcb = box(x, y, x + width, y + height)
    overhangs = {
        ref: body.difference(pcb)
        for ref, body in bodies.items()
        if not pcb.covers(body)
    }
    assert overhangs.keys() == C3_RAIL_WINDOWS.keys() == {"U3", "J1", "J3"}
    panel = box(x - 10, y - C3_TOP_RAIL, x + width + 10, y + height + 10)
    for ref, extent in overhangs.items():
        left, top, right, bottom = C3_RAIL_WINDOWS[ref]
        window = box(x + left, y + top, x + right, y + bottom)
        assert window.touches(pcb) and panel.contains(window)
        assert window.distance(panel.boundary) >= 5
        # Retain 2 mm nominal clearance beyond the overhanging body.
        assert window.covers(extent.buffer(2).difference(pcb)), ref


def test_mini_land_pattern(c3, bodies):
    """Espressif figure 11-1. The origin is the pad array centre, 2.7 mm below the body centre."""
    u = c3.by_ref["U3"]
    assert u.angle == 0 and u.xy == (126, 55.6)
    assert bodies["U3"].bounds == pytest.approx((119.4, 44.6, 132.6, 61.2))
    perimeter = {int(p.number): p for p in u.pads if p.number and p.number != "49"}
    assert set(perimeter) == set(range(1, 54)) - {49}

    def land(pin, x, y, w, h):
        p = perimeter[pin]
        assert p.xy == pytest.approx((126 + x, 55.6 + y))
        assert p.size == (w, h)
        assert p.on_layer("F.Mask") and p.on_layer("F.Paste")
        assert p.bounds(p.size)[1] >= 50.3 - 1e-6

    for i in range(11):
        land(1 + i, -5.9, -4 + i * 0.8, 0.8, 0.4)
        land(25 + i, 5.9, 4 - i * 0.8, 0.8, 0.4)
    for i in range(13):
        land(12 + i, -4.8 + i * 0.8, 4.9, 0.4, 0.8)
        land(36 + i, 4.8 - i * 0.8, -4.9, 0.4, 0.8)
    for n, (x, y) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1)), 50):
        land(n, x * 5.95, y * 4.95, 0.7, 0.7)
    thermal = [p for p in u.pads if p.number == "49"]
    assert len(thermal) == 21 and all(p.net == "GND" for p in thermal)
    grid = (-1.975, 0, 1.975)

    def local(p):
        return tuple(round(a - b, 3) for a, b in zip(p.xy, u.xy, strict=True))

    lands = [p for p in thermal if p.kind == "smd"]
    assert {local(p) for p in lands} == set(product(grid, repeat=2))
    assert all(p.size == (1.45, 1.45) and not p.on_layer("F.Paste") for p in lands)
    vias = [p for p in thermal if p.kind == "thru_hole"]
    bars = set(product(grid, (-0.988, 0.988)))
    assert {local(p) for p in vias} == bars | {(y, x) for x, y in bars}
    assert all(p.drill == (0.32, 0.32) and p.size == (0.62, 0.62) for p in vias)
    paste = [p for p in u.pads if not p.number and p.on_layer("F.Paste")]
    assert len(paste) == 9
    assert all(sum(p.edge_distance(q.xy) < 0 for q in paste) == 1 for p in lands)
    assert all(q.edge_distance(p.xy) > 0.16 for p in vias for q in paste)
    node = next(n for n, fp in c3.footprint_items() if fp.ref == "U3")
    (corner,) = (pad for pad in children(node, "pad") if children(pad, "chamfer"))
    assert corner[1] == "49" and values(corner, "at")[:2] == [-1.975, -1.975]
    assert str(values(corner, "chamfer")[0]) == "top_left"
    assert values(corner, "chamfer_ratio")[0] * 1.45 == pytest.approx(0.6, abs=1e-6)


def test_via_rings_and_signal_transitions(c3):
    """Keep standard annular rings even at U4 and avoid redundant signal vias."""
    transitions = 0
    for node in children(c3.tree, "via"):
        (net,) = values(node, "net")
        at = point_value(node, "at")
        (drill,) = values(node, "drill")
        (land,) = values(node, "size")
        assert land - drill >= 0.30 - 1e-6, (net, at)
        if net not in {"GND", "V12", "V3V3"}:
            layers = {t.layer for t in c3.tracks if t.net == net and at in t.ends}
            assert layers == {"F.Cu", "B.Cu"}, (net, at)
            transitions += 1
    assert transitions <= 17


@pytest.mark.parametrize(("net", "width"), [("V3V3", 1.2), ("V12", 1.0)])
def test_l3_supply_paths(c3, vias, net, width):
    """A disk of the specified diameter must reach every via before drilling."""
    pour = filled_copper(c3, "In2.Cu", net)
    assert isinstance(pour, Polygon)
    radius = width / 2
    core = max(get_parts(pour.buffer(-radius)), key=lambda part: part.area)
    for point, _ in vias[net]:
        assert point.distance(core) <= radius + 1e-6, (net, point)


def test_motor_power_and_returns(c3, vias):
    check_motor_feed(c3, ("C24", "C31"), vias["V12"])
    tracks = union_all(
        [
            LineString(t.ends).buffer(t.width / 2)
            for t in c3.tracks
            if t.net == "GND" and t.layer == "F.Cu"
        ]
    )
    check_5vout(
        c3,
        tracks,
        filled_copper(c3, "F.Cu", "GND"),
        vias["GND"],
        {"U8": "C20", "U9": "C27"},
    )
    # No other signal or supply may occupy the solid L2 reference.
    assert {
        values(z, "net")[0]
        for z in children(c3.tree, "zone")
        if values(z, "layer", []) == ["In1.Cu"]
    } == {"GND"}
    assert {t.net for t in c3.tracks if t.layer == "B.Cu"} == PHASES | {
        "SOL_SAFE",
        "TMC_BUS",
        "SOL_CMD",
        "DRV_DISABLE_CMD",
    }


def test_motion_and_uart_routes(c3, vias):
    """Keep straight runs and matched direct sense connections on both axes."""
    routes = defaultdict(list)
    for track in c3.tracks:
        routes[track.net, track.layer].append(track)
        (x, y), (u, v) = track.ends
        dx, dy = abs(x - u), abs(y - v)
        assert min(dx, dy, abs(dx - dy)) <= 1e-6, track

    def length(net, layer):
        return sum(dist(*t.ends) for t in routes[net, layer])

    # A total length limit also requires the entire route to stay on L1.
    for net, min_straight, max_total in (
        ("X_STEP", 16.94, 26.13),
        ("X_DIR", 11.97, 25.80),
        ("Y_STEP", 16.21, 23.86),
        ("Y_DIR", 17.12, 23.90),
        ("TMC_TX", 1.92, 1.93),
        ("BOOT_N", 2.53, 6.03),
        ("ACTUATOR_ARM", 2.99, 3.00),
        ("ACT_OE_N", 5.87, 14.43),
        ("TMC_BUS", 17.04, None),
        ("SOL_CMD", 4.20, None),
        ("DRV_DISABLE_CMD", 9.53, None),
        ("STATUS_ALARM_N", 11.1, None),
    ):
        # An on-route pad or tee can split a straight run.
        vertical = union_all(
            [LineString(t.ends) for t in routes[net, "F.Cu"] if t.start[0] == t.end[0]]
        )
        runs = get_parts(line_merge(vertical))
        assert any(p.length >= min_straight - 1e-6 for p in runs), net
        if max_total is not None:
            assert length(net, "F.Cu") <= max_total, net
            assert length(net, "B.Cu") == 0 and net not in vias, net

    # One vertical crossing to U6 and one 45° crossing to U7.
    for net, limit in (("SOL_CMD", 7.42), ("DRV_DISABLE_CMD", 2.96)):
        assert len(routes[net, "B.Cu"]) == 1
        assert length(net, "B.Cu") <= limit + 1e-6
    # The shared bus changes layer at a point on the horizontal driver link.
    uart = routes["TMC_BUS", "B.Cu"]
    assert len({y for t in uart for _, y in t.ends}) == 1
    assert length("TMC_BUS", "B.Cu") <= 9.05 + 1e-6
    assert length("TMC_BUS", "F.Cu") + length("TMC_BUS", "B.Cu") <= 39.60
    for axis, coil in product("XY", "AB"):
        net = f"{axis}_SENSE_{coil}"
        assert length(net, "F.Cu") == pytest.approx(2.49, abs=0.005)
        assert length(net, "B.Cu") == 0


def test_solenoid_crossing_and_x_spacing(c3, vias):
    """Only SOL_SAFE changes layers where it crosses the two X signals."""
    safe = [t for t in c3.tracks if t.net == "SOL_SAFE"]
    (crossing,) = [t for t in safe if t.layer == "B.Cu"]
    left, right = sorted(crossing.ends)
    assert left[1] == right[1]
    assert dist(left, right) <= 2.15 + 1e-6
    assert {left, right} == {(p.x, p.y) for p, _ in vias["SOL_SAFE"]}
    top = line_merge(union_all([LineString(t.ends) for t in safe if t.layer == "F.Cu"]))
    for ref, end in (("R23", left), ("U6", right)):
        pad = next(p for p in c3.by_ref[ref].pads if p.net == "SOL_SAFE")
        assert any(
            {line.coords[0], line.coords[-1]} == {end, pad.xy}
            for line in get_parts(top)
        )

    # Check edge clearance along the parallel run, excluding the U5 escape.
    runs = []
    for net in ("X_DIR", "X_STEP"):
        (run,) = [
            t
            for t in c3.tracks
            if t.net == net
            and t.start[0] == t.end[0]
            and min(t.start[1], t.end[1]) <= 66
            and max(t.start[1], t.end[1]) >= 77.6
        ]
        assert run.layer == "F.Cu" and run.width >= 0.18
        assert left[0] < run.start[0] < right[0]
        runs.append(run)
    direction, step = runs
    pitch = step.start[0] - direction.start[0]
    assert pitch - (step.width + direction.width) / 2 >= 0.50 - 1e-6
    for pad in c3.by_ref["R23"].pads:
        assert pad.bounds(pad.size)[2] < direction.start[0] - direction.width / 2


def test_interlock_alignment(c3, vias):
    """Keep the pull resistors in one row and both buffer inputs on axis."""
    assert len({c3.by_ref[ref].xy[1] for ref in ("R26", "R27", "R28")}) == 1
    for net, pull, buffer in (
        ("SOL_CMD", "R27", "U6"),
        ("DRV_DISABLE_CMD", "R28", "U7"),
    ):
        pull_xy, input_xy = (
            p.xy for ref in (pull, buffer) for p in c3.by_ref[ref].pads if p.net == net
        )
        entry, exit_via = sorted((p for p, _ in vias[net]), key=lambda p: p.y)
        assert exit_via.x == pull_xy[0] == input_xy[0]
        assert exit_via.y < pull_xy[1] < input_xy[1]
        dx = 0 if net == "SOL_CMD" else exit_via.y - entry.y
        assert exit_via.x - entry.x == pytest.approx(dx)
        # Both commands continue straight from the exit via through the pull.
        for start, end in pairwise(((exit_via.x, exit_via.y), pull_xy, input_xy)):
            assert any(
                t.net == net and t.layer == "F.Cu" and set(t.ends) == {start, end}
                for t in c3.tracks
            )
    # One common horizontal enable trace between the two rows of buffer pads.
    enable = [t for t in c3.tracks if t.net == "ACT_OE_N"]
    horizontal = [LineString(t.ends) for t in enable if t.start[1] == t.end[1]]
    trunk = line_merge(union_all(horizontal))
    assert isinstance(trunk, LineString) and trunk.length >= 4.98
    assert len(enable) <= 8


def test_probes(c3, bodies, vias):
    """Keep recovery, regulator, motor supply and driver probes by their circuits."""
    pads = {f.ref: f.pads[0] for f in c3.footprints if f.ref.startswith("TP")}
    expected = {
        "TP1": ("V3V3", "3V3"),
        "TP2": ("GND", "GND"),
        "TP3": ("GND", "GND"),
        "TP4": ("BOOT_N", "BOOT"),
        "TP5": ("GND", "GND"),
        "TP6": ("TMC_BUS", "TMC"),
        "TP7": ("DRIVERS_DISABLE", "ENN"),
        "TP8": ("V12", "12V"),
    }
    assert pads.keys() == expected.keys()
    silk = [
        t for t in children(c3.tree, "gr_text") if values(t, "layer") == ["F.SilkS"]
    ]
    for ref, (net, legend) in expected.items():
        p = pads[ref]
        assert p.net == net and p.on_layer("F.Cu")
        assert p.size == (1, 1) and p.on_layer("F.Mask") and not p.on_layer("F.Paste")
        (label,) = (
            t for t in silk if t[1] == legend and dist(values(t, "at")[:2], p.xy) < 2.5
        )
        lx, ly, angle = values(label, "at")
        assert angle == 0 and (lx == p.xy[0] or ly == p.xy[1])
        # Space for a 1.5 mm shank plus at least 0.35 mm to each body.
        centre = Point(p.xy)
        assert all(body.distance(centre) >= 1.10 for body in bodies.values())
        if net == "GND":
            assert min(centre.distance(v) for v, _ in vias["GND"]) <= 1.1
        elif net == "V12":
            assert filled_copper(c3, "F.Cu", net).covers(centre.buffer(0.5))
        else:
            assert any(
                t.net == net and t.layer == "F.Cu" and LineString(t.ends).covers(centre)
                for t in c3.tracks
            )
    assert all(
        dist(a.xy, b.xy) >= 2.0 - 1e-6 for a, b in combinations(pads.values(), 2)
    )
    for upper, lower in (("TP1", "TP2"), ("TP3", "TP4")):
        x, y = pads[upper].xy
        assert pads[lower].xy == pytest.approx((x, y + 2))
    assert pads["TP5"].xy[1] == pads["TP6"].xy[1]
    assert pads["TP5"].xy[0] < pads["TP6"].xy[0]
    assert dist(pads["TP4"].xy, c3.by_ref["R6"].xy) < 2
    assert dist(pads["TP1"].xy, c3.by_ref["C5"].xy) < 2.5
    assert dist(pads["TP8"].xy, c3.by_ref["J5"].xy) < 5.5
    # Center ENN on the existing three-way junction, with no probe stub.
    x, y = pads["TP7"].xy
    arms = [
        end
        for t in c3.tracks
        if t.net == "DRIVERS_DISABLE" and t.layer == "F.Cu" and (x, y) in t.ends
        for end in t.ends
        if end != (x, y)
    ]
    assert len(arms) == 3
    assert any(a == x and b < y for a, b in arms)  # U7
    assert any(a < x and b == y for a, b in arms)  # U8
    assert any(a > x and b == y for a, b in arms)  # U9
    for ref, net in (("R5", "TMC_BUS"), ("R29", "DRIVERS_DISABLE")):
        (pad,) = (p for p in c3.by_ref[ref].pads if p.number == "2")
        assert pad.net == net and pad.on_layer("F.Mask")
