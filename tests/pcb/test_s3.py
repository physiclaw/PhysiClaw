"""PCW-MC-S3 pin assignment, startup bias and actuator protection."""

import re
from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise
from math import dist

import pytest
from shapely import LineString, Point, Polygon, box, get_parts, union_all

from pcb.build import ROOT
from pcb.tools.board_data import THERMAL_DRILL_MM, fitted_parts, pad_center
from pcb.tools.inspection_views import lines_intersect
from pcb.tools.kicad_board import (
    Board,
    Footprint,
    children,
    point_value,
    read_kicad,
    rotate,
    values,
)
from tests.pcb.copper import legend_ink
from tests.pcb.r5_planes import check_5vout, check_motor_feed, filled_copper, via_lands


@pytest.fixture(scope="module")
def s3(load_board: Callable[[str], Board]) -> Board:
    return load_board("PCW-MC-S3")


def ground_vias(board):
    return {
        point_value(v, "at")
        for v in children(board.tree, "via")
        if values(v, "net") == ["GND"]
    }


def front_links(board, net):
    return {
        frozenset(t.ends) for t in board.tracks if t.net == net and t.layer == "F.Cu"
    }


def pad_nets(part: Footprint) -> dict[str, str]:
    return {p.number: p.net for p in part.pads if p.number}


def test_schematic_overview():
    """The eight clickable blocks should open the same functions as on R5."""

    def blocks(name):
        root = read_kicad(ROOT / name / "kicad" / f"{name}.kicad_sch")
        result = {}
        for sheet in children(root, "sheet"):
            project = values(values(sheet, "instances"), "project")
            page = int(values(values(project, "path"), "page")[0])
            file = next(
                p[2] for p in children(sheet, "property") if p[1] == "Sheetfile"
            )
            result[page] = file, point_value(sheet, "at"), point_value(sheet, "size")
        assert sorted(result) == list(range(2, 10))
        return result

    assert blocks("PCW-MC-S3") == blocks("PCW-MC-R5")


def test_schematic_gpio_assignments(s3):
    """Match the schematic notes and firmware table to the module and PCB."""
    cad = ROOT / s3.name / "kicad"
    sheet = read_kicad(cad / "schematics/02-mcu.kicad_sch")
    module = next(
        s
        for s in children(values(sheet, "lib_symbols"), "symbol")
        if s[1] == "Physiclaw:RF_Module_ESP32_S3_WROOM_1U"
    )
    pins = {
        values(pin, "number")[0]: values(pin, "name")[0]
        for unit in children(module, "symbol")
        for pin in children(unit, "pin")
    }
    # WROOM-1U table 3-1. The symbol uses USB aliases for IO19/20 and
    # names the exposed ground pad GND. RXD0/TXD0 are IO44/43 respectively.
    pin_order = (
        "GND 3V3 EN IO4 IO5 IO6 IO7 IO15 IO16 IO17 IO18 IO8 USB_D- USB_D+ "
        "IO3 IO46 IO9 IO10 IO11 IO12 IO13 IO14 IO21 IO47 IO48 IO45 "
        "IO0 IO35 IO36 IO37 IO38 IO39 IO40 IO41 IO42 RXD0 TXD0 IO2 IO1 GND GND"
    )
    assert pins == {str(n): name for n, name in enumerate(pin_order.split(), 1)}
    nets = pad_nets(fitted_parts(s3)["U3"])
    # The USB pins have function names on the symbol and GPIO numbers in the table.
    gpio = pins | {"13": "IO19", "14": "IO20"}
    connected = [
        (gpio[pad][2:], pad, net)
        for pad, net in nets.items()
        if gpio[pad].startswith("IO") and not net.startswith("unconnected-")
    ]
    readme = (cad.parent / "README.md").read_text(encoding="utf-8")
    table = readme.split("### GPIO assignments", 1)[1].split("###", 1)[0]
    documented: list[tuple[str, str, str]] = []
    for row in table.splitlines():
        if re.match(r"^\| \d", row):
            ios, pads, signals = (
                cell.strip().split(", ") for cell in row.split("|")[1:4]
            )
            documented.extend(zip(ios, pads, signals, strict=True))
    assert sorted(documented) == sorted(connected)

    assignments = {
        (net, number)
        for number, _, net in connected
        if net.startswith(("X_", "Y_"))
        or net in {"SOL_CMD", "ACTUATOR_ARM", "DRV_DISABLE_CMD"}
    }
    notes = "\n".join(t[1] for t in children(sheet, "text"))
    printed = re.findall(r"\b([A-Z_]+) on GPIO(\d+)\b", notes)
    assert sorted(printed) == sorted(assignments)


def test_ic_connections(s3):
    """Manufacturer pin order. U3 has its own module and strap checks below."""
    parts = fitted_parts(s3)
    expected = {
        "U4": ("TPS54302DDCR", "GND BUCK_SW V12 Net-(U4-FB) - BUCK_BST"),
        "U1": ("TLV803EA30DBZR", "GND RESET_SINK V3V3"),
        "U2": (
            "TPD4E05U06DQAR",
            "USB_DP_CONN USB_DM_CONN GND - USB_VBUS - - GND USB_DM_CONN USB_DP_CONN",
        ),
        "U7": ("SN74LVC1G125DBVR", "ACT_OE_N SOL_CMD GND SOL_SAFE V3V3"),
        "U5": ("SN74LVC1G132DBVR", "ACTUATOR_ARM ESP_EN GND ACT_OE_N V3V3"),
        "U6": ("SN74LVC1G125DBVR", "ACT_OE_N DRV_DISABLE_CMD GND DRIVERS_DISABLE V3V3"),
    }
    # TMC2209 §§2.2 and 3.1 allow an open VREF and grounded pin 25.
    for ref, axis, ms1 in (("U8", "X", "GND"), ("U9", "Y", "V3V3")):
        expected[ref] = (
            "TMC2209-LA-T",
            f"{axis}_B2 DRIVERS_DISABLE GND {axis}_CPO {axis}_CPI {axis}_VCP GND "
            f"{axis}_5VOUT {ms1} GND - - GND TMC_BUS V3V3 {axis}_STEP - GND "
            f"{axis}_DIR GND {axis}_A2 V12 {axis}_SENSE_A {axis}_A1 GND "
            f"{axis}_B1 {axis}_SENSE_B V12 GND",
        )
    assert {r for r in parts if r.startswith("U")} == expected.keys() | {"U3"}
    for ref, (mpn, wiring) in expected.items():
        assert parts[ref].fields["MPN"] == mpn
        actual = {
            (p.number, "-" if p.net.startswith("unconnected-") else p.net)
            for p in parts[ref].pads
            if p.number
        }
        assert actual == {(str(i), n) for i, n in enumerate(wiring.split(), 1)}, ref


def test_local_bypasses(s3):
    """Pad-centre limits in mm are S3 layout budgets, not datasheet ratings."""
    parts = fitted_parts(s3)
    vias = ground_vias(s3)
    returns = {
        (a, b)
        for track in s3.tracks
        if track.net == "GND" and track.layer == "F.Cu"
        for a, b in (track.ends, track.ends[::-1])
        if b in vias
    }
    for ic, pin, cap, value, span in (
        ("U4", "3", "C6", "47u", 3.2),
        ("U1", "3", "C2", "100n", 3),
        ("U3", "2", "C4", "22u", 4),
        ("U3", "2", "C5", "100n", 2),
        ("U3", "3", "C1", "1u", 2),
        ("U7", "5", "C15", "100n", 2),
        ("U5", "5", "C12", "100n", 2),
        ("U6", "5", "C13", "100n", 2),
        ("U8", "15", "C18", "100n", 2.2),
        ("U9", "15", "C25", "100n", 2.2),
        ("U8", "22", "C17", "100n", 3.2),
        ("U9", "22", "C24", "100n", 3.2),
        ("U8", "28", "C20", "100n", 2.8),
        ("U9", "28", "C27", "100n", 2.8),
    ):
        part = parts[cap]
        assert part.fields["Value"].split()[0] == value, cap
        assert pad_nets(part) == {"1": pad_nets(parts[ic])[pin], "2": "GND"}, cap
        assert dist(pad_center(parts[ic], pin), pad_center(part, "1")) <= span, cap
        ground = next(p for p in part.pads if p.number == "2")
        assert any(
            ground.edge_distance(a) <= 0 and dist(ground.xy, v) <= 1.5
            for a, v in returns
        ), cap


def test_driver_pump_and_regulator(s3):
    """TMC2209 §§3.1 and 21.3. Keep the regulator return off the ground fill."""
    parts = fitted_parts(s3)
    for driver, pump, storage, bypass, bulk in (
        ("U8", "C21", "C22", "C19", "C23"),
        ("U9", "C28", "C29", "C26", "C30"),
    ):
        nets = pad_nets(parts[driver])
        for cap, value, first, second in (
            (pump, "22n / 50V", "4", "5"),
            (storage, "100n / 50V", "6", "22"),
            (bypass, "4.7u / 25V", "8", "29"),
            (bulk, "220u / 35V", "22", "29"),
        ):
            assert parts[cap].fields["Value"] == value, cap
            assert pad_nets(parts[cap]) == {"1": nets[first], "2": nets[second]}, cap
    tracks = union_all(
        [
            LineString(t.ends).buffer(t.width / 2)
            for t in s3.tracks
            if t.net == "GND" and t.layer == "F.Cu"
        ]
    )
    check_5vout(
        s3,
        tracks,
        filled_copper(s3, "F.Cu", "GND"),
        via_lands(s3)["GND"],
        {"U8": "C19", "U9": "C26"},
    )


def test_module_and_reserved_pins(s3):
    module = fitted_parts(s3)["U3"]
    assert module.fields["MPN"] == "ESP32-S3-WROOM-1U-N16R8"
    assert module.fields["LCSC"] == "C3013946"
    assert module.land == "Physiclaw:RF_Module_ESP32-S3-WROOM-1U"
    assert module.angle == 0
    # Espressif module datasheet, table 3-1. Use module pad numbers, not GPIOs.
    # Table 4-5 selects USB JTAG with IO3 high when strap selection is enabled.
    # IO45/46 and the octal PSRAM pins IO35–37 stay unloaded.
    nets = pad_nets(module)
    assert set(nets) == {str(i) for i in range(1, 42)}
    assert {
        pin: net for pin, net in nets.items() if not net.startswith("unconnected-")
    } == {
        "1": "GND",
        "2": "V3V3",
        "3": "ESP_EN",
        "9": "USB_PRESENT_N",
        "13": "USB_DM",
        "14": "USB_DP",
        "15": "JTAG_SEL",
        "17": "ACTUATOR_ARM",
        "18": "X_DIR",
        "19": "X_STEP",
        "20": "DRV_DISABLE_CMD",
        "21": "TMC_TX",
        "22": "TMC_BUS",
        "23": "Y_DIR",
        "24": "Y_STEP",
        "25": "SOL_CMD",
        "27": "BOOT_N",
        "38": "STATUS_IDLE",
        "39": "STATUS_ALARM",
        "40": "GND",
        "41": "GND",
    }
    ground = [p for p in module.pads if p.number == "41"]
    assert all(p.net == "GND" for p in ground)
    (land,) = (p for p in ground if p.kind == "smd")
    assert land.size == (3.7, 3.7)
    drills = [p for p in ground if p.kind == "thru_hole"]
    assert len(drills) == 12
    for pad in drills:
        assert pad.drill == (THERMAL_DRILL_MM, THERMAL_DRILL_MM)
        assert land.edge_distance(pad.xy) <= -pad.size[0] / 2
    assert len([p for p in module.pads if not p.number and p.on_layer("F.Paste")]) == 9


def test_s3_module_land_pattern(s3):
    """Espressif ESP32-S3-WROOM-1U, figure 11-2, viewed from above."""
    module = fitted_parts(s3)["U3"]
    x, y = module.xy
    centers = (
        [(-8.75, -8.41 + i * 1.27) for i in range(14)]
        + [(-6.985 + i * 1.27, 9.35) for i in range(12)]
        + [(8.75, 8.10 - i * 1.27) for i in range(14)]
    )
    for number, (dx, dy) in enumerate(centers, 1):
        (pad,) = (p for p in module.pads if p.number == str(number))
        assert pad.xy == pytest.approx((x + dx, y + dy))
        assert pad.size == (1.5, 0.9)
        assert pad.angle % 180 == (90 if 15 <= number <= 26 else 0)
    cx, cy = x - 1.5, y - 0.69
    (land,) = (p for p in module.pads if p.number == "41" and p.kind == "smd")
    assert land.xy == pytest.approx((cx, cy))
    assert not land.on_layer("F.Paste")
    openings = [p for p in module.pads if not p.number and p.on_layer("F.Paste")]
    assert all(p.size == (0.9, 0.9) for p in openings)
    assert {p.xy for p in openings} == {
        (round(cx + dx, 6), round(cy + dy, 6))
        for dx in (-1.4, 0, 1.4)
        for dy in (-1.4, 0, 1.4)
    }


def test_buck_pin_one_marker(s3):
    """Keep the U4 triangle beside pin 1 and clear of the tented ground vias."""

    def triangle_on_front(node):
        (poly,) = (
            p for p in children(node, "fp_poly") if values(p, "layer") == ["F.SilkS"]
        )
        return poly

    node, part = next(item for item in s3.footprint_items() if item[1].ref == "U4")
    marker = triangle_on_front(node)
    points = values(marker, "pts")
    folder = ROOT / s3.name / "kicad/libraries/Physiclaw.pretty"
    template = read_kicad(folder / "Texas_DDC0006A.kicad_mod")
    assert points == values(triangle_on_front(template), "pts")

    x, y = part.xy
    triangle = [rotate(u, v, part.angle) for _, u, v in points]
    tip, a, b = sorted(triangle)
    px, py = pad_center(part, "1")
    assert px < x + tip[0] < x + a[0]
    assert a[0] == pytest.approx(b[0])
    assert y + tip[1] == pytest.approx(py)
    width = values(values(marker, "stroke"), "width")[0]
    ink = Polygon(triangle).buffer(width / 2)
    for via in children(s3.tree, "via"):
        vx, vy = point_value(via, "at")
        assert ink.distance(Point(vx - x, vy - y)) > values(via, "drill")[0] / 2


def test_buck_routes_to_the_right(s3):
    """Follow C6 down to U4, right to L1, down to C10, then left to C9."""
    parts = fitted_parts(s3)
    u4, l1 = parts["U4"], parts["L1"]
    cap, vin = pad_center(parts["C6"], "1"), pad_center(u4, "3")
    (feed,) = (
        point_value(via, "at")
        for via in children(s3.tree, "via")
        if values(via, "net") == ["V12"] and point_value(via, "at")[0] == vin[0]
    )
    assert cap[0] == feed[0] == vin[0]
    assert cap[1] < feed[1] < vin[1]
    links = front_links(s3, "V12")
    assert {frozenset((cap, feed)), frozenset((feed, vin))} <= links
    switch = pad_center(u4, "2")
    start, output = pad_center(l1, "1"), pad_center(l1, "2")
    assert switch[0] < start[0] < output[0]
    assert switch[1] == start[1] == output[1]
    assert dist(switch, start) <= 4
    c10, c9 = (pad_center(parts[ref], "1") for ref in ("C10", "C9"))
    assert start[0] == c9[0] < c10[0] == output[0]
    assert output[1] < c10[1] == c9[1]
    assert dist(output, c10) <= 4.5

    fb = pad_center(u4, "4")
    r17 = pad_center(parts["R17"], "1")
    r18 = pad_center(parts["R18"], "2")
    c7 = pad_center(parts["C7"], "2")
    assert c7[0] < r18[0] < r17[0] < fb[0] < switch[0]
    assert c7[1] == r18[1] == r17[1] == fb[1]
    for ref in ("R18", "C7"):
        assert fb[1] < pad_center(parts[ref], "1")[1] < c9[1]
    local = {"BUCK_SW", "BUCK_BST", pad_nets(u4)["4"]}
    assert not any(values(v, "net")[0] in local for v in children(s3.tree, "via"))
    for track in s3.tracks:
        if track.net in local:
            assert track.layer == "F.Cu"


def test_usb_reset_and_driver_connections(s3):
    contacts = defaultdict(set)
    for part in s3.footprints:
        for pad in part.pads:
            contacts[pad.net].add(f"{part.ref}.{pad.number}")

    # Check every load on these nets, including the two orientations of J1.
    expected = {
        "USB_DM_CONN": "J1.A7 J1.B7 R9.1 U2.2 U2.9",
        "USB_DP_CONN": "J1.A6 J1.B6 R10.1 U2.1 U2.10",
        "USB_DM": "R9.2 U3.13",
        "USB_DP": "R10.2 U3.14",
        "USB_CC1": "J1.A5 R3.1",
        "USB_CC2": "J1.B5 R7.1",
        "USB_VBUS": "J1.A4 J1.A9 J1.B4 J1.B9 R4.1 R8.1 C3.1 U2.5",
        "VBUS_BASE": "Q1.1 R4.2 R5.1",
        "USB_PRESENT_N": "Q1.3 R6.2 U3.9",
        "BOOT_N": "R11.2 TP4.1 U3.27",
        "JTAG_SEL": "R12.2 U3.15",
        "ESP_EN": "C1.1 R1.2 R2.2 SW1.1 TP1.1 U3.3 U5.2",
        "ACTUATOR_ARM": "R21.1 U3.17 U5.1",
        "ACT_OE_N": "R24.2 U7.1 U5.4 U6.1",
        "SOL_CMD": "R30.1 U3.25 U7.2",
        "DRV_DISABLE_CMD": "R22.2 U3.20 U6.2",
        "DRIVERS_DISABLE": "R25.2 TP12.1 U9.2 U6.4 U8.2",
        "SOL_ENABLE": "R26.2 Q3.1 R28.1",
        "VIN_RAW": "J2.1 F1.1",
        "VIN_FUSED": "F1.2 Q2.5 Q2.6 Q2.7 Q2.8",
        "TMC_TX": "R23.1 U3.21",
        "TMC_BUS": "R23.2 TP10.1 U9.14 U3.22 U8.14",
        "X_STEP": "R32.1 U3.19 U8.16",
        "X_DIR": "U3.18 U8.19",
        "Y_STEP": "R35.1 U3.24 U9.16",
        "Y_DIR": "U3.23 U9.19",
        "STATUS_IDLE": "R15.1 R16.1 U3.38",
        "STATUS_ALARM": "R13.1 R14.1 U3.39",
    }
    for net, pins in expected.items():
        assert contacts[net] == set(pins.split()), net

    parts = fitted_parts(s3)
    assert parts["Q1"].fields["MPN"] == "MMBT3904"
    assert parts["U2"].fields["MPN"] == "TPD4E05U06DQAR"
    assert {"SW1.2", "C15.2", "Q1.2", "U2.3", "U2.8"} <= contacts["GND"]
    # Keep ARM, SOL and both STEPs low and disable both buffers and drivers
    # when their respective outputs are high impedance.
    assert {"R21.2", "R28.2", "R30.2", "R32.2", "R35.2"} <= contacts["GND"]
    assert {"R22.1", "R24.1", "R25.1"} <= contacts["V3V3"]
    assert {"R2.1", "R12.1", "R11.1", "R6.1"} <= contacts["V3V3"]
    assert {"R5.2", "R8.2", "R7.2", "R3.2", "C3.2"} <= contacts["GND"]
    for value, references in {
        "22R": "R9 R10",
        "100k": "R5",
        "10k": "R2 R6 R8 R11 R12 R21 R22 R24 R25 R30 R32 R35",
        "47k": "R28",
        "47.5k": "R4",
        "5.1k": "R7 R3",
        "1k": "R23",
    }.items():
        for ref in references.split():
            assert parts[ref].fields["Value"] == value, ref


PROBE_LABELS = [
    "EN",
    "GND",
    "GND",
    "IO0",
    "3V3",
    "GND",
    "12V",
    "GND",
    "GND",
    "TMC",
    "GND",
    "ENN",
]


def test_probe_map(s3, load_board):
    """Check the probe assignments against MC-R5 and one local legend per bare pad."""

    def probes(board):
        return {f.ref: f for f in board.footprints if f.ref.startswith("TP")}

    pads = probes(s3)
    reference = probes(load_board("PCW-MC-R5"))
    assert reference.keys() == {f"TP{i}" for i in range(1, 9)}
    assert pads.keys() == {f"TP{i}" for i in range(1, len(PROBE_LABELS) + 1)}
    marks = [
        (text[1], values(text, "at")[:2])
        for text in children(s3.tree, "gr_text")
        if values(text, "layer") == ["F.SilkS"]
    ]
    # Match by function, as S3 numbers each pair from top to bottom.
    r5_signals = {
        "EN": "TP2",
        "IO0": "TP4",
        "3V3": "TP1",
        "12V": "TP5",
        "TMC": "TP7",
        "ENN": "TP8",
    }
    land = reference["TP3"].land
    for i, label in enumerate(PROBE_LABELS, 1):
        ref = f"TP{i}"
        part = pads[ref]
        if label == "GND":
            assert pad_nets(part) == {"1": "GND"}
        else:
            assert pad_nets(part) == pad_nets(reference[r5_signals[label]])
        assert part.land == land
        assert {
            "board_only",
            "exclude_from_bom",
            "exclude_from_pos_files",
        } <= part.attributes
        (pad,) = part.pads
        assert pad.kind == "smd" and pad.shape == "circle"
        assert pad.size == (1, 1)
        assert set(pad.layers) == {"F.Cu", "F.Mask"}
        assert all(
            other.edge_distance(pad.xy) - pad.radius >= 0.45
            for neighbor in s3.footprints
            if neighbor.ref != ref
            for other in neighbor.pads
        ), ref
        ((x, y),) = (pos for t, pos in marks if t == label and dist(pos, pad.xy) < 2)
        if i == 1:
            assert abs(x - pad.xy[0]) <= 0.3 and y < pad.xy[1]
        elif i in (7, 8):
            assert x < pad.xy[0] and y == pad.xy[1]
        elif i == 11:
            # Place GND between the two rows of tented vias by R37.
            assert (x, y) == pytest.approx((pad.xy[0] + 1.90, pad.xy[1] - 0.15))
        else:
            assert x > pad.xy[0] and y == pad.xy[1]


def test_probe_instructions(s3):
    """The bench table and Chinese routing guide must agree with the probe legends."""
    expected = {f"TP{i}": label for i, label in enumerate(PROBE_LABELS, 1)}
    readme = (ROOT / s3.name / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (TP\d+) \| (\w+) \| (\w+) \|", readme, re.M)
    assert [(ref, label) for ref, label, _ in rows] == list(expected.items())
    for ref, _, net in rows:
        assert pad_nets(s3.by_ref[ref]) == {"1": net}

    guide = readme.split("### 分区查线", 1)[1].split("## Firmware", 1)[0]
    assert set(re.findall(r"(TP\d+)（(\w+)）", guide)) == set(expected.items())
    refs = set(re.findall(r"(?<![a-zA-Z0-9])(?:[CDFJQRU]|SW|TP)\d+", guide))
    assert refs <= s3.by_ref.keys()


def test_front_legends_follow_r5(s3, load_board):
    """Keep MC-R5's front legends and use one type size at all probes."""

    def legends(board):
        result = defaultdict(list)
        for text in children(board.tree, "gr_text"):
            if values(text, "layer") != ["F.SilkS"]:
                continue
            (font,) = children(values(text, "effects"), "font")
            height, width = values(font, "size")
            assert height == 1
            result[text[1]].append((width, *values(font, "thickness")))
        return result

    expected = legends(load_board("PCW-MC-R5"))
    for label in set(PROBE_LABELS):
        expected[label] = [(0.70, 0.15)] * PROBE_LABELS.count(label)
    assert legends(s3) == expected


def test_silkscreen_gerber_line_endings(tmp_path):
    path = tmp_path / "front.gto"
    # A capacitor outline followed by KiCad's solder mask subtraction.
    gerber = (
        b"%FSLAX46Y46*%\n%MOMM*%\n%LPD*%\n%ADD10C,0.15*%\nD10*\n"
        b"X0Y0D02*\nG75*\nG02*\nX8240000Y0I4120000J0D01*\n"
        b"%LPC*%\nX0Y0D03*\n%LPD*%\nM02*\n"
    )
    path.write_bytes(gerber)
    ink = legend_ink(path)
    windows = gerber.replace(b"\n", b"\r\n")
    path.write_bytes(windows)
    assert legend_ink(path).equals_exact(ink, 0)

    path.write_bytes(windows.replace(b"M02*", b"X0Y0D03*\r\nM02*"))
    with pytest.raises(ValueError, match="Unexpected legend polarity"):
        legend_ink(path)


def test_silkscreen_reading_direction(s3):
    """Only rear labels are mirrored when viewed from the component side."""
    for text in children(s3.tree, "gr_text"):
        (layer,) = values(text, "layer")
        if layer in {"F.SilkS", "B.SilkS"}:
            justify = values(values(text, "effects"), "justify", [])
            assert ("mirror" in map(str, justify)) == (layer == "B.SilkS"), text[1]


def test_local_probe_returns(s3):
    """Keep a ground contact near each measurement and a short path to L2."""
    parts = s3.by_ref
    for upper, lower in (
        ("TP3", "TP4"),
        ("TP5", "TP6"),
        ("TP7", "TP8"),
        ("TP9", "TP10"),
    ):
        x, y = parts[upper].xy
        lx, ly = parts[lower].xy
        assert x == lx and ly - y == pytest.approx(1.65)
    assert dist(parts["TP1"].xy, parts["TP2"].xy) <= 4.5
    assert dist(parts["TP11"].xy, parts["TP12"].xy) <= 3
    returns = ground_vias(s3)
    for ref, part in parts.items():
        if ref.startswith("TP") and part.pads[0].net == "GND":
            assert min(dist(part.xy, via) for via in returns) <= 1.1, ref


def test_reset_and_recovery(s3):
    parts = s3.by_ref
    assert {ref for ref in parts if ref.startswith("SW")} == {"SW1"}
    assert parts["SW1"].fields["Value"] == "RESET"
    for pin, probe in (("1", "TP3"), ("2", "TP4")):
        x, y = pad_center(parts["R11"], pin)
        px, py = parts[probe].xy
        assert parts["R11"].layer == "F.Cu" and x < px and py == y


def test_inline_probes(s3):
    """Probe existing straight runs and the T where ENN splits to U8 and U9."""
    for ref in ("TP1", "TP5", "TP10", "TP12"):
        (pad,) = s3.by_ref[ref].pads
        neighbors = []
        for layer, net, a, b, _ in s3.tracks:
            if net == pad.net and pad.xy in (a, b):
                assert layer == "F.Cu"
                neighbors.append(b if a == pad.xy else a)
        if ref == "TP12":
            left, stem, right = sorted(neighbors)
            x, y = pad.xy
            assert left[0] < x == stem[0] < right[0]
            assert stem[1] < y == left[1] == right[1]
        else:
            a, b = neighbors
            assert dist(a, pad.xy) + dist(pad.xy, b) == pytest.approx(dist(a, b))


def test_power_indicator_above_boot_pullup(s3):
    parts = fitted_parts(s3)
    led, limit, boot = (parts[ref] for ref in ("D3", "R19", "R11"))
    assert pad_nets(led) == {"1": "GND", "2": "POWER_LED_A"}
    assert pad_nets(limit) == {"1": "V3V3", "2": "POWER_LED_A"}
    assert limit.fields["Value"] == "2.2k"
    assert parts["C7"].xy[0] == limit.xy[0]
    assert parts["R18"].xy[0] == led.xy[0] == boot.xy[0]
    assert 0 < boot.xy[1] - led.xy[1] < 4
    assert pad_center(limit, "2")[1] == pad_center(led, "2")[1]

    # R19 and R11 have separate branches from the same 3.3 V via.
    supply = pad_center(limit, "1")
    pullup = pad_center(boot, "1")
    feed = (supply[0], pullup[1])
    assert any(
        values(v, "net") == ["V3V3"] and point_value(v, "at") == feed
        for v in children(s3.tree, "via")
    )
    links = front_links(s3, "V3V3")
    assert {frozenset((supply, feed)), frozenset((pullup, feed))} <= links


@pytest.mark.parametrize(
    ("label", "pull", "limit", "led"),
    [("ALARM", "R13", "R14", "D1"), ("IDLE", "R15", "R16", "D2")],
)
def test_status_indicator_rows(s3, label, pull, limit, led):
    """Each GPIO runs horizontally through the pull-down tap to its LED."""
    parts = fitted_parts(s3)
    signal, anode = f"STATUS_{label}", f"{label}_LED_A"
    source = next(p for p in parts["U3"].pads if p.net == signal)
    assert pad_nets(parts[pull]) == {"1": signal, "2": "GND"}
    assert pad_nets(parts[limit]) == {"1": signal, "2": anode}
    assert pad_nets(parts[led]) == {"1": "GND", "2": anode}
    y = parts[led].xy[1]
    assert y == parts[limit].xy[1] == pad_center(parts[pull], "1")[1]
    tracks = [t for t in s3.tracks if t.net in (signal, anode)]
    assert len(tracks) == 3
    for track in tracks:
        assert track.layer == "F.Cu"
        a, b = sorted(track.ends)
        assert a[1] == b[1] == y
    # Both edges of the straight trace leave the module inside its pad.
    first = min(tracks, key=lambda t: min(t.start[0], t.end[0]))
    half_width = first.width / 2
    for edge in (y - half_width, y + half_width):
        assert source.edge_distance((source.xy[0], edge)) <= 0
    ground = set()
    for via in children(s3.tree, "via"):
        net = values(via, "net")[0]
        assert net not in (signal, anode)
        if net == "GND":
            ground.add(point_value(via, "at"))
    for ref, pin in ((led, "1"), (pull, "2")):
        x, row = pad_center(parts[ref], pin)
        assert any(vy == row and 0 < vx - x <= 1 for vx, vy in ground)


def test_usb_rows(s3):
    parts = fitted_parts(s3)
    rows = ("R6", "R9", "R10")  # VBUS detection, D−, D+
    assert {parts[ref].xy[0] for ref in rows} == {parts["Q1"].xy[0]}
    assert all(parts[a].xy[1] < parts[b].xy[1] for a, b in pairwise(rows))
    assert parts["U1"].xy[0] == parts["R4"].xy[0] == parts["R5"].xy[0]

    # The lower VBUS contact goes directly to R8 under the CC2 resistor.
    ends = {pad_center(parts["J1"], "A9"), pad_center(parts["R8"], "1")}
    assert len({y for _, y in ends}) == 1
    assert any(
        s.layer == "F.Cu" and s.net == "USB_VBUS" and {s.start, s.end} == ends
        for s in s3.tracks
    )


def test_solenoid_control_and_output(s3):
    """Keep the gate and supply columns straight and the output on the front."""
    parts = fitted_parts(s3)
    links = defaultdict(set)
    for track in s3.tracks:
        net = track.net
        if net.startswith("SOL_"):
            assert track.layer == "F.Cu"
        if track.layer == "F.Cu":
            links[net].add(frozenset(track.ends))
    assert not any(
        values(v, "net")[0].startswith("SOL_") for v in children(s3.tree, "via")
    )

    def straight_run(net, pins, *, vertical=True):
        points = [pad_center(parts[ref], pin) for ref, pin in pins]
        for a, b in pairwise(points):
            if vertical:
                assert a[0] == b[0] and a[1] < b[1], net
            else:
                assert a[1] == b[1] and a[0] < b[0], net
            assert frozenset((a, b)) in links[net], net

    # R30 sits below the input. R28 branches down from the base drive.
    straight_run("SOL_CMD", [("U7", "2"), ("R30", "1")])
    straight_run("SOL_SAFE", [("U7", "4"), ("R26", "1")], vertical=False)
    straight_run("SOL_ENABLE", [("R26", "2"), ("Q3", "1")], vertical=False)
    straight_run("SOL_ENABLE", [("R26", "2"), ("R28", "1")])
    # R29 is a pull-up on the gate.
    straight_run("SOL_GATE_SINK", [("Q3", "3"), ("R27", "1")], vertical=False)
    straight_run("SOL_GATE", [("R27", "2"), ("R29", "2"), ("Q4", "4")])
    straight_run("V12", [("C14", "1"), ("C16", "1"), ("Q4", "1")])
    drains = [("Q4", pin) for pin in "5678"]
    straight_run("SOL_POS", [*drains, ("J3", "1")], vertical=False)
    straight_run("SOL_POS", [("R31", "1"), ("D6", "1")], vertical=False)
    straight_run("SOL_OUT_LED_A", [("R31", "2"), ("D7", "2")])


def test_solenoid_wiring_labels(s3):
    """J3 is rotated 180° from MC-R5. Check the drawn signs against the nets."""
    part = fitted_parts(s3)["J3"]
    terminals = {p.net: p.xy[1] for p in part.pads}
    ground, pwm = terminals["GND"], terminals["SOL_POS"]
    assert ground < pwm
    for layer in ("F.SilkS", "B.SilkS"):
        # The two signs have horizontal strokes. Only + has a vertical one.
        horizontal: list[tuple[float, float]] = []
        vertical: list[tuple[float, float]] = []
        for line in children(s3.tree, "gr_line"):
            if values(line, "layer") != [layer]:
                continue
            a, b = point_value(line, "start"), point_value(line, "end")
            if dist(a, part.xy) < 10:
                strokes = horizontal if a[1] == b[1] else vertical
                strokes.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        minus, plus = sorted(horizontal, key=lambda point: point[1])
        assert minus[0] == pytest.approx(plus[0])
        assert len(vertical) == 1 and vertical[0] == pytest.approx(plus)
        if layer == "F.SilkS":
            assert 0 < ground - minus[1] < 4
            assert 0 < plus[1] - pwm < 4
        else:
            assert (minus[1], plus[1]) == pytest.approx((ground, pwm))
    rear = {
        t[1]: values(t, "at")[1]
        for t in children(s3.tree, "gr_text")
        if values(t, "layer") == ["B.SilkS"]
    }
    assert rear["GND"] == ground and rear["12V PWM"] == pwm


def test_motor_winding_labels(s3):
    """The rear pin names and winding brackets follow the actual header pads."""
    labels = {
        values(t, "at")[0]: t[1]
        for t in children(s3.tree, "gr_text")
        if values(t, "layer") == ["B.SilkS"] and t[1] in {"A1", "A2", "B1", "B2"}
    }
    bridges = set()
    for line in children(s3.tree, "gr_line"):
        if values(line, "layer") == ["B.SilkS"]:
            a, b = sorted(point_value(line, key) for key in ("start", "end"))
            if a[1] == b[1]:
                bridges.add((a[0], b[0]))
    for ref in ("J4", "J5"):
        pads = {p.net[-2:]: p.xy[0] for p in fitted_parts(s3)[ref].pads if p.number}
        for pin, x in pads.items():
            assert labels[x] == pin
        for winding in ("A", "B"):
            assert (pads[winding + "2"], pads[winding + "1"]) in bridges


def test_input_protection_placement(s3):
    parts = fitted_parts(s3)
    q2, d4, d5 = parts["Q2"], parts["D4"], parts["D5"]
    assert q2.angle % 360 == 180
    assert parts["F1"].xy[0] < q2.xy[0] < parts["U8"].xy[0]
    assert d4.xy[1] < q2.xy[1] < parts["J2"].xy[1]
    assert pad_nets(d4) == {"1": "V12", "2": "GND"}
    assert dist(pad_center(d4, "1"), pad_center(q2, "3")) < 6
    assert pad_nets(d5) == {"1": "V12", "2": "REV_GATE"}
    assert d4.xy[0] < d5.xy[0] == parts["R10"].xy[0]
    assert parts["R20"].xy[1] < d5.xy[1] < q2.xy[1]
    # The gate turns once at the clamp, then heads straight up to R20.
    gate = [t.ends for t in s3.tracks if t.net == "REV_GATE"]
    assert len(gate) == 2
    ((x, y),) = set(gate[0]) & set(gate[1])
    assert next(p for p in d5.pads if p.number == "2").edge_distance((x, y)) <= 0
    (qx, qy), (rx, ry) = sorted(set(gate[0] + gate[1]) - {(x, y)})
    assert x == rx and ry < y < qy
    assert x - qx == pytest.approx(qy - y)


def test_straight_input_traces(s3):
    """One horizontal run to F1, then one vertical run through all four drains."""
    parts = fitted_parts(s3)
    jack = pad_center(parts["J2"], "1")
    raw, fused = (pad_center(parts["F1"], n) for n in ("1", "2"))
    drains = [pad for pad in parts["Q2"].pads if pad.net == "VIN_FUSED"]
    assert {pad.number for pad in drains} == {"5", "6", "7", "8"}
    assert jack[0] < raw[0] and jack[1] == raw[1]
    assert raw[0] == fused[0] and raw[1] > fused[1]
    assert all(pad.xy[1] < fused[1] for pad in drains)
    for net in ("VIN_RAW", "VIN_FUSED"):
        assert not any(values(v, "net") == [net] for v in children(s3.tree, "via"))
        (trace,) = (s for s in s3.tracks if s.net == net)
        assert trace.layer == "F.Cu"
        width = trace.width
        assert width >= 1.5
        a, b = trace.ends
        if net == "VIN_RAW":
            assert {a, b} == {jack, raw}
            continue

        assert a[0] == b[0] == fused[0]
        assert all(pad.xy[0] == fused[0] for pad in drains)
        assert {a[1], b[1]} == {fused[1], min(pad.xy[1] for pad in drains)}
        fuse = next(pad for pad in parts["F1"].pads if pad.number == "2")
        for pad in [fuse, *drains]:
            for x in (a[0] - width / 2, a[0] + width / 2):
                assert pad.edge_distance((x, pad.xy[1])) <= 0


def test_interlock_rows(s3):
    """The two gates share a row between the ESP32 and the motor drivers."""
    parts = fitted_parts(s3)
    for row in (
        ("R12", "R21", "R22", "R23"),
        ("U5", "U6"),
        ("C12", "R32", "R25", "C13", "R35"),
    ):
        assert len({parts[ref].xy[1] for ref in row}) == 1
    assert parts["R26"].xy[0] == parts["R28"].xy[0]


def test_compact_motor_row(s3):
    parts = fitted_parts(s3)
    left, right = parts["C23"], parts["C30"]
    j4, j5 = parts["J4"], parts["J5"]
    assert left.xy[1] == right.xy[1]
    assert left.xy[0] < pad_center(j4, "4")[0] < j4.xy[0]
    assert j4.xy[0] < pad_center(j5, "4")[0] < j5.xy[0] < right.xy[0]
    # Measure the free space between the header housings and the capacitor cans.
    housing_width, can_radius = 12.4, 4.0
    j4_x, j5_x = (
        (pad_center(header, "1")[0] + pad_center(header, "4")[0]) / 2
        for header in (j4, j5)
    )
    gap = (right.xy[0] - left.xy[0] - 2 * (can_radius + housing_width)) / 3
    assert gap >= 1.2
    outer = can_radius + gap + housing_width / 2
    assert (j4_x, j5_x) == pytest.approx(
        (left.xy[0] + outer, right.xy[0] - outer), abs=0.001
    )
    x, y = parts["U8"].xy, parts["U9"].xy
    assert x[1] == y[1] < j4.xy[1] == j5.xy[1]
    assert parts["U8"].angle == parts["U9"].angle
    pitch = y[0] - x[0]
    assert pitch == pytest.approx(18.45)
    # Match the local placements while allowing different paths to J4 and J5.
    for a, b in (
        ("R33", "R36"),
        ("R34", "R37"),
        ("C17", "C24"),
        ("C19", "C26"),
        ("C20", "C27"),
        ("C21", "C28"),
        ("C22", "C29"),
    ):
        left_x, row = parts[a].xy
        assert parts[b].xy == pytest.approx((left_x + pitch, row))


def test_motor_bulk_caps_use_plane(s3):
    """Keep the MC-R5 2 mm parallel supply path between both bulk capacitors."""
    parts = fitted_parts(s3)
    posts = check_motor_feed(s3, ("C23", "C30"), via_lands(s3)["V12"])
    # The cross feed is a pour. Its via groups join L3 on both sides and
    # between the two motor connectors, away from the L4 phase tracks.
    left, right = (parts[ref].xy[0] for ref in ("J4", "J5"))
    assert sum(p.x < left for p in posts) >= 4
    assert sum(left < p.x < right for p in posts) >= 4
    assert sum(right < p.x for p in posts) >= 4
    last_row = max(parts[ref].xy[1] for ref in ("C21", "C28"))
    for track in s3.tracks:
        if track.net == "V12":
            assert all(y <= last_row for _, y in track.ends)


def test_l3_supply_and_thermal_paths(s3):
    """A 1 mm wide path must reach each power via on its own L3 pour."""
    vias = via_lands(s3)
    for net in ("V12", "V3V3"):
        area = filled_copper(s3, "In2.Cu", net)
        assert isinstance(area, Polygon)
        core = max(get_parts(area.buffer(-0.5)), key=lambda p: p.area)
        for post, radius in vias[net]:
            assert area.covers(post.buffer(radius)), (net, post)
            assert post.distance(core) <= 0.5, (net, post)
    ground = filled_copper(s3, "In2.Cu", "GND")
    parts = fitted_parts(s3)
    for ref, number in (("U3", "41"), ("U8", "29"), ("U9", "29")):
        (ep,) = (
            p
            for p in parts[ref].pads
            if p.number == number and p.kind == "smd" and p.on_layer("F.Cu")
        )
        assert ground.covers(box(*ep.bounds(ep.size))), ref


@pytest.mark.parametrize("net", ["X_DIR", "X_STEP", "Y_DIR", "Y_STEP"])
def test_motion_routes(s3, net):
    """X fans left before R32. Y drops past both rear crossings."""
    assert not any(values(v, "net") == [net] for v in children(s3.tree, "via"))
    parts = fitted_parts(s3)
    driver = "U8" if net.startswith("X_") else "U9"
    straight: dict[float, float] = defaultdict(float)
    vertical: set[tuple[float, float]] = set()
    horizontal = []
    diagonals = set()
    length = 0.0
    for track in s3.tracks:
        if track.net != net:
            continue
        assert track.layer == "F.Cu"
        a, b = track.ends
        length += dist(a, b)
        if a[0] == b[0]:
            vertical.update((a, b))
            # R32 splits the straight X_STEP run into two collinear tracks.
            straight[a[0]] += dist(a, b)
        elif a[1] == b[1]:
            horizontal.append(dist(a, b))
        else:
            (x1, y1), (x2, y2) = sorted((a, b), key=lambda p: p[1])
            assert abs(x2 - x1) == pytest.approx(y2 - y1)
            assert dist(a, b) <= 5.4
            diagonals.add((y1, x2 > x1))
    assert max(straight.values()) >= 6.5
    turns = [right for _, right in sorted(diagonals)]
    if driver == "U8":
        assert turns == [False] and not horizontal
        assert 0 < length <= 13.5
    else:
        assert turns == [True, True]
        (span,) = horizontal
        assert span >= 6 and 0 < length <= 20
    for ref in ("U3", driver):
        pad = next(p for p in parts[ref].pads if p.net == net)
        assert any(pad.edge_distance(point) <= 0 for point in vertical), ref


def rear_crossings(s3, net):
    """Each rear segment must start and finish at its own pair of vias."""
    rear = [s.ends for s in s3.tracks if s.net == net and s.layer == "B.Cu"]
    vias = {
        point_value(v, "at")
        for v in children(s3.tree, "via")
        if values(v, "net") == [net]
    }
    assert len(vias) == 2 * len(rear)
    assert vias == {p for pair in rear for p in pair}
    return rear


def test_driver_uart_crossing(s3):
    """UART splits below R23 and passes under both vertical Y traces."""
    tracks = s3.tracks
    tx = [s for s in tracks if s.net == "TMC_TX"]
    assert tx and all(s.layer == "F.Cu" for s in tx)
    assert not rear_crossings(s3, "TMC_TX")
    ((a, b),) = rear_crossings(s3, "TMC_BUS")
    assert a[1] == b[1] and 0 < dist(a, b) <= 2.5
    # Keep the single T at R23 even when the outer branches use 45° bends.
    bus = defaultdict(list)
    for s in tracks:
        if s.net == "TMC_BUS" and s.layer == "F.Cu":
            p, q = s.ends
            bus[p].append(q)
            bus[q].append(p)
    ((x, y),) = (p for p, arms in bus.items() if len(arms) > 2)
    left, stem, right = sorted(bus[x, y])
    assert left[0] < stem[0] == x < right[0]
    assert stem[1] < y == left[1] == right[1] == a[1]
    assert right == min(a, b)
    rx = next(p for p in fitted_parts(s3)["R23"].pads if p.net == "TMC_BUS")
    assert rx.edge_distance(stem) <= 0
    oe = max(rear_crossings(s3, "ACT_OE_N"), key=lambda pair: pair[0][0])
    assert oe[0][1] < a[1]
    module = fitted_parts(s3)["U3"]
    for net in ("Y_DIR", "Y_STEP"):
        source = next(p.xy for p in module.pads if p.net == net)
        segments = (s.ends for s in tracks if s.net == net and s.layer == "F.Cu")
        (drop,) = (pair for pair in segments if source in pair)
        assert drop[0][0] == drop[1][0]
        assert lines_intersect(oe, drop) and lines_intersect((a, b), drop)


def test_motor_connector_lanes(s3):
    """Keep the rear phase routes direct from their vias to the connector pins."""
    vias = defaultdict(list)
    for via in children(s3.tree, "via"):
        vias[values(via, "net")[0]].append(point_value(via, "at"))
    rear = defaultdict(list)
    for track in s3.tracks:
        if track.layer == "B.Cu":
            rear[track.net].append(track)
    (y_b2,) = vias["Y_B2"]
    x_turns = set()
    for ref in ("J4", "J5"):
        for pad in fitted_parts(s3)[ref].pads:
            if not pad.number:
                continue
            tracks = rear[pad.net]
            # Walk back from each pin. Both B2 vias and Y_B1 sit directly
            # above their pins. Y_A2 reaches its pin column on the first diagonal.
            slopes: list[int | None] = [0]
            if pad.net in {"X_A1", "X_A2", "X_B1", "Y_A1"}:
                slopes.extend([1, 0])
            # A2 leaves its via horizontally to clear the A1 ground return.
            if pad.net.endswith("_A2"):
                slopes.extend([-1, None])
            point = pad.xy
            for slope in slopes:
                if slope == 1 and pad.net == "Y_A1":
                    # The last offset finishes before the four straight runs into J5.
                    assert point[1] < y_b2[1]
                (track,) = (t for t in tracks if point in t.ends)
                tracks.remove(track)
                assert track.width == 0.73
                (other,) = {track.start, track.end} - {point}
                if slope == 1 and ref == "J4":
                    x_turns.add(other[1])
                if slope is None:
                    assert other[1] == point[1] and 0 < other[0] - point[0] <= 1.2
                else:
                    assert other[1] < point[1]
                    assert point[0] - other[0] == pytest.approx(
                        slope * (point[1] - other[1])
                    )
                point = other
            assert not tracks
            assert vias[pad.net] == [point]
    assert len(x_turns) == 1


def test_reset_supervisor_branch(s3):
    """U1 runs straight right to R1, then straight up to the shared EN line."""
    parts = fitted_parts(s3)
    reset = pad_center(parts["U1"], "2")
    sink, en = (pad_center(parts["R1"], n) for n in ("1", "2"))
    pullup = pad_center(parts["R2"], "2")
    cap = pad_center(parts["C1"], "1")
    junction = (en[0], pullup[1])
    assert reset[0] < sink[0] == en[0] < pullup[0] < cap[0]
    assert reset[1] == sink[1] > en[1] > pullup[1] == cap[1]

    assert front_links(s3, "RESET_SINK") == {frozenset((reset, sink))}
    assert frozenset((en, junction)) in front_links(s3, "ESP_EN")
    assert dist(reset, sink) + dist(en, junction) <= 3


def test_enable_runs_on_front(s3):
    """EN reaches the interlock on the front without a via."""
    (gate,) = (p for p in fitted_parts(s3)["U5"].pads if p.number == "2")
    assert not any(values(v, "net") == ["ESP_EN"] for v in children(s3.tree, "via"))
    ends: set[tuple[float, float]] = set()
    for track in s3.tracks:
        if track.net == "ESP_EN":
            assert track.layer == "F.Cu"
            ends.update(track.ends)
    assert any(gate.edge_distance(p) <= 0 for p in ends)


def test_arm_and_x_fanout(s3):
    """R21 is an inline tap on the first of three equally spaced diagonals."""
    diagonals = defaultdict(list)
    for track in s3.tracks:
        net = track.net
        if net not in {"ACTUATOR_ARM", "X_DIR", "X_STEP"}:
            continue
        assert track.layer == "F.Cu"
        a, b = track.ends
        if a[0] != b[0]:
            assert sum(a) == pytest.approx(sum(b))
            diagonals[net].append((a, b))
    tap = pad_center(s3.by_ref["R21"], "1")
    arm = diagonals["ACTUATOR_ARM"]
    assert len(arm) == 2 and all(tap in segment for segment in arm)
    # Parallel 45° lines have constant x + y along their length.
    direction, step = (sum(diagonals[net][0][0]) for net in ("X_DIR", "X_STEP"))
    assert sum(tap) < direction < step
    assert direction - sum(tap) == pytest.approx(step - direction)


def test_interlock_crossings(s3):
    """The gate signal has two short horizontal crossings on the rear."""
    runs = rear_crossings(s3, "ACT_OE_N")
    assert len(runs) == 2
    for a, b in runs:
        assert a[1] == b[1] and 0 < dist(a, b) < 4

    # The two front tracks and the right-hand rear span form one straight line.
    parts = fitted_parts(s3)
    u6, u7 = (pad_center(parts[ref], "1") for ref in ("U6", "U7"))
    right_span = max(runs, key=lambda pair: pair[0][0])
    left, right = sorted(right_span)
    assert u6[1] == left[1] == right[1] == u7[1]
    assert u6[0] < left[0] < right[0] < u7[0]
    front = front_links(s3, "ACT_OE_N")
    assert {frozenset((u6, left)), frozenset((right, u7))} <= front


def test_driver_sense_routes(s3):
    """Match the four shunt feeds by width and keep two local ground vias each."""
    grounds = ground_vias(s3)
    paths = []
    for ref in ("R33", "R34", "R36", "R37"):
        pads = {pad.number: pad for pad in fitted_parts(s3)[ref].pads}
        returns = {xy for xy in grounds if dist(xy, pads["2"].xy) < 1.5}
        assert len(returns) >= 2, ref
        grounds -= returns
        lengths: dict[float, float] = defaultdict(float)
        for track in s3.tracks:
            if track.net == pads["1"].net:
                assert track.layer == "F.Cu"
                lengths[track.width] += dist(*track.ends)
        assert lengths, ref
        paths.append(lengths)
    for path in paths[1:]:
        assert path == pytest.approx(paths[0], abs=0.01)


def test_preserve_mc01_actuator_circuits(s3, pcb_board):
    original, updated = fitted_parts(pcb_board), fitted_parts(s3)
    # Compare both the part selection and the wiring on the actual boards.
    for previous, ref in (
        ("U2", "U1"),
        ("R3", "R1"),
        ("C7", "C1"),
        ("C8", "C4"),
        ("C9", "C5"),
        ("U6", "U7"),
        ("U7", "U5"),
        ("U8", "U6"),
        ("R17", "R28"),
        ("R20", "R30"),
        ("R23", "R21"),
        ("R24", "R22"),
        ("R25", "R24"),
        ("R35", "R25"),
        ("Q3", "Q3"),
        ("Q4", "Q4"),
        ("D2", "D6"),
        ("U9", "U8"),
        ("U10", "U9"),
        ("R32", "R33"),
        ("R33", "R34"),
        ("R37", "R36"),
        ("R38", "R37"),
        ("J2", "J3"),
        ("J4", "J4"),
        ("J5", "J5"),
    ):
        assert updated[ref].fields["LCSC"] == original[previous].fields["LCSC"], ref
        expected = {
            pin: net.replace(
                "unconnected-(" + previous + "-", "unconnected-(" + ref + "-"
            )
            for pin, net in pad_nets(original[previous]).items()
        }
        if ref == "U5":
            # The NAND gate inputs are interchangeable. The S3 routes ARM to pin 1.
            expected["1"], expected["2"] = expected["2"], expected["1"]
        assert pad_nets(updated[ref]) == expected, ref


def test_s3_designators_are_consecutive(s3):
    numbers = defaultdict(set)
    for ref in s3.by_ref:
        prefix = ref.rstrip("0123456789")
        numbers[prefix].add(ref)
    for prefix, refs in numbers.items():
        assert refs == {f"{prefix}{i}" for i in range(1, len(refs) + 1)}
