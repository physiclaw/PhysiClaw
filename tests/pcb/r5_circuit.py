"""PCW-MC-R5 circuit, thermal and signal-integrity checks."""

import heapq
import math
from collections import defaultdict

from pcb.tools.board_data import THERMAL_DRILL_MM, require
from pcb.tools.kicad_board import Board, Point, children, point_value, values
from tests.pcb.r5_planes import THERMALS, USB_DATA

# Datasheet order, including exposed pads. A pin marked NC by the vendor
# can still carry a routed net, e.g. the USB feedthroughs on U4.
BUFFER = ("SN74LVC1G125DBVR", "OE_N A GND Y VCC")
DRIVER = (
    "TMC2209-LA-T",
    "OB2 ENN GND CPO CPI VCP SPREAD 5VOUT MS1/AD0 MS2/AD1 DIAG INDEX CLK "
    "PDN_UART VCC_IO STEP VREF GND DIR STDBY OA2 VS BRA OA1 NC OB1 BRB VS EP",
)
IC_PINS = {
    "U1": ("TPS54302DDCR", "GND SW VIN FB EN BOOT"),
    "U2": ("TLV803EA30DBZR", "GND RESET_N VDD"),
    "U3": (
        "ESP32-C3FH4X",
        "LNA_IN VDD3P3 VDD3P3 GPIO0 GPIO1 GPIO2 CHIP_EN GPIO3 GPIO4 GPIO5 "
        "VDD3P3_RTC GPIO6 GPIO7 GPIO8 GPIO9 GPIO10 VDD3P3_CPU VDD_SPI "
        "NC NC NC NC NC NC GPIO18/USB_DM GPIO19/USB_DP GPIO20 GPIO21 "
        "XTAL_N XTAL_P VDDA VDDA EP",
    ),
    "U4": ("TPD4E05U06DQAR", "D1+ D1- GND D2+ D2- NC NC GND NC NC"),
    "U5": ("SN74LVC1G132DBVR", "A B GND Y VCC"),
    "U6": BUFFER,
    "U7": BUFFER,
    "U8": DRIVER,
    "U9": DRIVER,
}


def check_wiring(board: Board) -> None:
    parts = {part.ref: part for part in board.footprints}
    ics = {ref for ref in parts if ref.startswith("U")}
    require(ics == IC_PINS.keys(), f"Review IC list changes: {ics ^ IC_PINS.keys()}")
    checked: dict[str, set[str]] = defaultdict(set)

    def pins(ref: str, expected: dict[str, str | None]) -> None:
        for pin, net in expected.items():
            actual = [p.net for p in parts[ref].pads if p.number == pin]
            if net is None:
                require(
                    len(actual) == 1
                    and (not actual[0] or actual[0].startswith("unconnected-")),
                    f"{ref}.{pin} must remain unconnected",
                )
            else:
                require(
                    set(actual) == {net},
                    f"{ref}.{pin} should connect to {net}, found {actual}",
                )
        checked[ref].update(expected)

    for ref, (mpn, _) in IC_PINS.items():
        require(
            parts[ref].fields["MPN"] == mpn
            and not parts[ref].attributes.intersection({"dnp", "board_only"}),
            f"Expected fitted {ref} ({mpn})",
        )

    def resistor(ref: str, value: str, a: str, b: str) -> None:
        require(
            parts[ref].fields["Value"] == value
            and {p.net for p in parts[ref].pads} == {a, b},
            f"Expected {ref} ({value}) between {a} and {b}",
        )

    def capacitor(ref: str, value: str, positive: str, negative: str = "GND") -> None:
        pins(ref, {"1": positive, "2": negative})
        require(
            parts[ref].fields["Value"].split()[0] == value, f"Expected {ref} {value}"
        )

    # The IC list excludes a USB bridge. Check the discrete stages as well.
    require(
        {ref for ref in parts if ref.startswith("Q")} == {"Q1", "Q2", "Q3", "Q4"},
        "Review the VBUS, solenoid and reverse-polarity transistor stages",
    )
    # QFN pad -> net and every attached component. A new load can change a
    # strap, the reset delay or the VBUS thresholds without breaking ERC.
    signals = {
        "4": ("X_STEP", {"R31", "U8"}),
        "5": ("ACTUATOR_ARM", {"R23", "U5"}),
        "6": ("DRV_DISABLE_CMD", {"R26", "U7"}),
        "7": ("ESP_EN", {"C8", "R4", "R5", "SW1", "TP2", "U5"}),
        "8": ("SOL_CMD", {"R25", "U6"}),
        "9": ("X_DIR", {"U8"}),
        "10": ("Y_DIR", {"U9"}),
        "12": ("TMC_BUS", {"R6", "TP7", "U8", "U9"}),
        "13": ("TMC_TX", {"R6"}),
        "14": ("STATUS_ALARM_N", {"D5", "R29"}),
        "15": ("BOOT_N", {"R7", "TP4"}),
        "16": ("Y_STEP", {"R34", "U9"}),
        "18": ("VDD_SPI", {"C17"}),
        "25": ("USB_DM", {"R15"}),
        "26": ("USB_DP", {"R14"}),
        "27": ("STATUS_IDLE_N", {"D2", "R8"}),
        "28": ("USB_PRESENT_N", {"R12"}),
    }
    expected_loads = {net: refs | {"U3"} for net, refs in signals.values()}
    # When the buffers float, the fitted bias network must still shut off both loads.
    expected_loads.update(
        {
            "VBUS_N": {"Q1", "R13", "R12"},
            "RESET_SINK": {"U2", "R4"},
            "ACT_OE_N": {"U5", "U6", "U7", "R24"},
            "DRIVERS_DISABLE": {"U7", "U8", "U9", "R27", "TP8"},
            "SOL_SAFE": {"U6", "R21"},
            "SOL_ENABLE": {"R21", "R19", "Q2"},
            "SOL_GATE_SINK": {"Q2", "R20"},
            "SOL_GATE": {"R20", "R22", "Q3"},
        }
    )
    loads = defaultdict(set)
    for part in board.footprints:
        for pad in part.pads:
            # SW1 has two physical pads per logical terminal.
            loads[pad.net].add((part.ref, pad.number))
    for net, refs in expected_loads.items():
        actual = sorted(ref for ref, _ in loads[net])
        require(
            actual == sorted(refs),
            f"Review {net} loads: expected {sorted(refs)}, found {actual}",
        )
        for ref in refs:
            if ref.startswith("TP"):
                continue
            require(
                not parts[ref].attributes.intersection(
                    {"dnp", "board_only", "exclude_from_bom", "exclude_from_pos_files"}
                ),
                f"{net} requires fitted {ref}",
            )
    pins(
        "U3",
        {
            **{pin: net for pin, (net, _) in signals.items()},
            "2": "VDD_RF",
            "3": "VDD_RF",
            "11": "V3V3",
            "17": "V3V3",
            "29": "XTAL_N",
            "30": "XTAL_P",
            "31": "V3V3",
            "32": "V3V3",
            "33": "GND",
        },
    )
    # Wired operation leaves RF open. FH4X does not bond out the flash bus.
    pins("U3", dict.fromkeys(("1", "19", "20", "21", "22", "23", "24")))

    pins("Y1", {"1": "XTAL_P_LOAD", "2": "GND", "3": "XTAL_N", "4": "GND"})
    pins("L2", {"1": "V3V3", "2": "VDD_RF"})
    pins("L3", {"1": "XTAL_P", "2": "XTAL_P_LOAD"})
    for ref, code in (
        ("U3", "C39731285"),
        ("Y1", "C5444549"),
        ("L2", "C395081"),
        ("L3", "C516790"),
        ("C11", "C541363"),
        ("C12", "C541363"),
    ):
        require(parts[ref].fields["LCSC"] == code, f"Expected {ref} {code}")
    for ref, net, value in (
        ("C2", "V12", "100n"),
        ("C4", "V3V3", "47u"),
        ("C5", "V3V3", "47u"),
        ("C6", "V12", "47u"),
        ("C7", "V3V3", "100n"),
        ("C8", "ESP_EN", "1u"),
        ("C9", "V3V3", "22u"),
        ("C10", "V3V3", "100n"),
        ("C11", "XTAL_P_LOAD", "25p"),
        ("C12", "XTAL_N", "25p"),
        ("C13", "V3V3", "1u"),
        ("C14", "V3V3", "10n"),
        ("C15", "VDD_RF", "10u"),
        ("C16", "VDD_RF", "10u"),
        ("C17", "VDD_SPI", "1u"),
        ("C18", "V3V3", "100n"),
        ("C19", "V3V3", "100n"),
        ("C20", "USB_VBUS", "100n"),
        ("C21", "V12", "10u"),
        ("C22", "V12", "100n"),
        ("C23", "V3V3", "100n"),
        ("C24", "V3V3", "100n"),
        ("C25", "V3V3", "100n"),
        ("C26", "V12", "220u"),
    ):
        capacitor(ref, value, net)

    # J3 powers both rails. J1 is for USB data and VBUS sensing only.
    for ref, mpn in (
        ("F1", "0466005.NRHF"),
        ("D3", "SS34"),
        ("D6", "SMBJ13A"),
        ("D7", "BZT52C12"),
        ("Q1", "MMBT3904"),
        ("Q2", "MMBT3904"),
        ("Q3", "AO4407A"),
        ("Q4", "AO4407A"),
        ("C2", "CL10B104KB8NNNC"),
        ("R19", "0603WAF1002T5E"),
        ("L1", "FXL0630-6R8-M"),
    ):
        require(
            parts[ref].fields["MPN"] == mpn, f"Review substitution for {ref} ({mpn})"
        )
    pins("J3", {"1": "VIN_RAW", "2": "GND"})
    pins("F1", {"1": "VIN_RAW", "2": "VIN_FUSED"})
    pins("Q4", {"1": "V12", "2": "V12", "3": "V12", "4": "REV_GATE"})
    pins("Q4", dict.fromkeys(("5", "6", "7", "8"), "VIN_FUSED"))
    pins("D7", {"1": "V12", "2": "REV_GATE"})
    pins("D6", {"1": "V12", "2": "GND"})
    resistor("R30", "100k", "REV_GATE", "GND")
    pins(
        "U1",
        {
            "1": "GND",
            "2": "BUCK_SW",
            "3": "V12",
            "4": "Net-(U1-FB)",
            "5": None,
            "6": "BUCK_BST",
        },
    )
    capacitor("C1", "100n", "BUCK_BST", "BUCK_SW")
    capacitor("C3", "220p", "V3V3", "Net-(U1-FB)")
    pins("L1", {"1": "BUCK_SW", "2": "V3V3"})
    resistor("R1", "4.7k", "Net-(U1-FB)", "GND")
    resistor("R2", "22k", "V3V3", "Net-(U1-FB)")
    pins("J1", {"A5": "USB_CC1", "B5": "USB_CC2", "SH": "GND"})
    pins("J1", dict.fromkeys(("A1", "A12", "B1", "B12"), "GND"))
    pins("J1", dict.fromkeys(("A4", "A9", "B4", "B9"), "USB_VBUS"))
    require(
        {f.ref for f in board.footprints for p in f.pads if p.net == "USB_VBUS"}
        == {"J1", "U4", "C20", "R11"},
        "Unexpected USB power path",
    )
    for ref, net, contact, protection in (
        ("R15", "USB_DM", "7", ("2", "9")),
        ("R14", "USB_DP", "6", ("1", "10")),
    ):
        connector = net + "_CONN"
        pins("J1", {side + contact: connector for side in "AB"})
        pins("U4", dict.fromkeys(protection, connector))
        resistor(ref, "22R", connector, net)
        require(
            loads[connector]
            == {("J1", "A" + contact), ("J1", "B" + contact), (ref, "1")}
            | {("U4", pin) for pin in protection},
            f"Review additional USB data loads on {connector}",
        )

    # Q1 senses VBUS. R12 limits current while the boot ROM drives UART0 TX.
    pins(
        "U4", {"3": "GND", "4": None, "5": "USB_VBUS", "6": None, "7": None, "8": "GND"}
    )
    pins("Q1", {"1": "VBUS_BASE", "2": "GND", "3": "VBUS_N"})
    resistor("R11", "47.5k", "USB_VBUS", "VBUS_BASE")
    resistor("R10", "100k", "VBUS_BASE", "GND")
    resistor("R13", "10k", "V3V3", "VBUS_N")
    resistor("R12", "10k", "VBUS_N", "USB_PRESENT_N")
    resistor("R16", "5.1k", "USB_CC2", "GND")
    resistor("R17", "5.1k", "USB_CC1", "GND")

    pins("SW1", {"1": "ESP_EN", "2": "GND"})
    # Keep the probe map tied to the actual copper and out of assembly files.
    probes = {
        "TP1": "V3V3",
        "TP2": "ESP_EN",
        "TP3": "GND",
        "TP4": "BOOT_N",
        "TP5": "V12",
        "TP6": "GND",
        "TP7": "TMC_BUS",
        "TP8": "DRIVERS_DISABLE",
    }
    test_points = {ref for ref in parts if ref.startswith("TP")}
    require(
        test_points == probes.keys(),
        f"Review test pad changes: {test_points ^ probes.keys()}",
    )
    for ref, net in probes.items():
        pins(ref, {"1": net})
        part = parts[ref]
        require(
            {"board_only", "exclude_from_bom", "exclude_from_pos_files"}
            <= part.attributes
            and len(part.pads) == 1
            and part.pads[0].kind == "smd"
            and set(part.pads[0].layers) == {"F.Cu", "F.Mask"},
            f"Expected one top-side test pad without paste or placement at {ref}",
        )
    pins("U2", {"1": "GND", "2": "RESET_SINK", "3": "V3V3"})
    resistor("R4", "820R", "RESET_SINK", "ESP_EN")
    pins("D1", {"1": "GND", "2": "POWER_LED_A"})
    pins("D2", {"1": "STATUS_IDLE_N", "2": "IDLE_LED_A"})
    pins("D4", {"1": "GND", "2": "SOL_OUT_LED_A"})
    pins("D5", {"1": "STATUS_ALARM_N", "2": "ALARM_LED_A"})
    resistor("R3", "2.2k", "V3V3", "POWER_LED_A")
    resistor("R18", "5.1k", "SOL_POS", "SOL_OUT_LED_A")
    resistor("R28", "2.2k", "V3V3", "ALARM_LED_A")
    resistor("R9", "2.2k", "V3V3", "IDLE_LED_A")
    pins("U5", {"1": "ESP_EN", "2": "ACTUATOR_ARM", "4": "ACT_OE_N"})
    pins("U6", {"1": "ACT_OE_N", "2": "SOL_CMD", "4": "SOL_SAFE"})
    pins("U7", {"1": "ACT_OE_N", "2": "DRV_DISABLE_CMD", "4": "DRIVERS_DISABLE"})
    for ref in ("U5", "U6", "U7"):
        pins(ref, {"3": "GND", "5": "V3V3"})

    # Check the entire switched-positive path, including the flyback diode.
    resistor("R19", "10k", "SOL_ENABLE", "GND")
    resistor("R21", "2.2k", "SOL_SAFE", "SOL_ENABLE")
    resistor("R20", "1k", "SOL_GATE_SINK", "SOL_GATE")
    resistor("R22", "2.2k", "V12", "SOL_GATE")
    pins("Q2", {"1": "SOL_ENABLE", "2": "GND", "3": "SOL_GATE_SINK"})
    pins("Q3", {"1": "V12", "2": "V12", "3": "V12", "4": "SOL_GATE"})
    pins("Q3", dict.fromkeys(("5", "6", "7", "8"), "SOL_POS"))
    for ref in ("D3", "J2"):
        pins(ref, {"1": "SOL_POS", "2": "GND"})

    resistor("R6", "1k", "TMC_TX", "TMC_BUS")
    for ref, axis, header, address, shunts, caps in (
        (
            "U8",
            "X",
            "J4",
            "GND",
            ("R32", "R33"),
            ("C27", "C28", "C29", "C31", "C32", "C33", "C30"),
        ),
        (
            "U9",
            "Y",
            "J5",
            "V3V3",
            ("R35", "R36"),
            ("C34", "C35", "C36", "C37", "C38", "C39", "C40"),
        ),
    ):
        a1, a2, b1, b2 = (f"{axis}_{phase}" for phase in ("A1", "A2", "B1", "B2"))
        pins(header, {"1": a1, "2": a2, "3": b1, "4": b2})
        pins(
            ref,
            {
                "1": b2,
                "2": "DRIVERS_DISABLE",
                "3": "GND",
                "4": axis + "_CPO",
                "5": axis + "_CPI",
                "6": axis + "_VCP",
                "7": "GND",
                "8": axis + "_5VOUT",
                "9": address,
                "10": "GND",
                "11": None,
                "12": None,
                "13": "GND",
                "14": "TMC_BUS",
                "15": "V3V3",
                "16": axis + "_STEP",
                "17": None,
                "18": "GND",
                "19": axis + "_DIR",
                "20": "GND",
                "21": a2,
                "22": "V12",
                "23": axis + "_SENSE_A",
                "24": a1,
                "25": "GND",
                "26": b1,
                "27": axis + "_SENSE_B",
                "28": "V12",
                "29": "GND",
            },
        )
        resistor(shunts[0], "0.1R / 1W", axis + "_SENSE_A", "GND")
        resistor(shunts[1], "0.1R / 1W", axis + "_SENSE_B", "GND")
        vs_a, logic, regulator, vs_b, pump, vcp, bulk = caps
        capacitor(vs_a, "100n", "V12")
        capacitor(logic, "100n", "V3V3")
        capacitor(regulator, "4.7u", axis + "_5VOUT")
        capacitor(vs_b, "100n", "V12")
        capacitor(pump, "22n", axis + "_CPO", axis + "_CPI")
        capacitor(vcp, "100n", axis + "_VCP", "V12")
        capacitor(bulk, "220u", "V12")
    for ref, net, bias in (
        ("R5", "ESP_EN", "V3V3"),
        ("R7", "BOOT_N", "V3V3"),
        ("R8", "STATUS_IDLE_N", "V3V3"),
        ("R23", "ACTUATOR_ARM", "GND"),
        ("R24", "ACT_OE_N", "V3V3"),
        ("R25", "SOL_CMD", "GND"),
        ("R26", "DRV_DISABLE_CMD", "V3V3"),
        ("R27", "DRIVERS_DISABLE", "V3V3"),
        ("R29", "STATUS_ALARM_N", "V3V3"),
        ("R31", "X_STEP", "GND"),
        ("R34", "Y_STEP", "GND"),
    ):
        resistor(ref, "10k", net, bias)

    for ref, (_, functions) in IC_PINS.items():
        numbers = {str(n) for n in range(1, len(functions.split()) + 1)}
        pads = {p.number for p in parts[ref].pads if p.number}
        require(
            pads == checked[ref] == numbers,
            f"Incomplete datasheet pin coverage for {ref}",
        )


def check_clock(board: Board) -> None:
    """Measure the three sections of the external 40 MHz oscillator circuit."""
    parts = {part.ref: part for part in board.footprints}
    crystal = parts["Y1"]
    # Minimum edge-to-edge separation between the clock pads and Y1 body.
    w, h = (3.2, 2.5) if crystal.angle % 180 == 0 else (2.5, 3.2)
    x, y = crystal.xy
    for pad in parts["U3"].pads:
        if pad.number in {"29", "30"}:
            left, top, right, bottom = pad.bounds(pad.size)
            dx = max(0, left - x - w / 2, x - w / 2 - right)
            dy = max(0, top - y - h / 2, y - h / 2 - bottom)
            require(math.hypot(dx, dy) >= 2 - 1e-6, f"Y1 too close to U3.{pad.number}")

    lengths = {"XTAL_P": 0.0, "XTAL_P_LOAD": 0.0, "XTAL_N": 0.0}
    for tag in ("segment", "via", "arc"):
        for item in children(board.tree, tag):
            (net,) = values(item, "net")
            if net in lengths:
                require(
                    tag == "segment" and values(item, "layer") == ["F.Cu"],
                    f"Expected only straight top-layer traces on {net}",
                )
                lengths[net] += math.dist(
                    point_value(item, "start"), point_value(item, "end")
                )
    require(all(lengths.values()), "Missing crystal route")


def _pad_grid(center: Point, side: int, pitch: float) -> set[Point]:
    """Square arrays relative to the centre of a QFN exposed pad."""
    offsets = [(i - (side - 1) / 2) * pitch for i in range(side)]
    return {
        (round(center[0] + x, 6), round(center[1] + y, 6))
        for x in offsets
        for y in offsets
    }


def check_thermal_holes(board: Board) -> None:
    """Keep the 0.32 mm tool exclusive to the three QFN exposed pads."""
    require(not board.capped_vias, "Unexpected fill on a routed via")
    for ref, (number, count) in THERMALS.items():
        (part,) = [f for f in board.footprints if f.ref == ref]
        (land,) = [
            p
            for p in part.pads
            if p.number == number and p.kind == "smd" and p.on_layer("F.Cu")
        ]
        drills = [p for p in part.pads if p.drill[0]]

        require(
            land.size == (3.7, 3.7)
            and land.on_layer("F.Mask")
            and len(drills) == count
            and {p.xy for p in drills} == _pad_grid(land.xy, math.isqrt(count), 1.0),
            f"Check {part.ref} exposed pad and thermal via grid",
        )
        windows = [
            p
            for p in part.pads
            if p.on_layer("F.Paste") and land.edge_distance(p.xy) <= 0
        ]
        require(
            len(windows) == 4
            and {p.xy for p in windows} == _pad_grid(land.xy, 2, 1.85)
            and all(p.size == (1.49, 1.49) and p.radius == 0.25 for p in windows),
            f"Check {part.ref} exposed-pad stencil windows",
        )
        for p in drills:
            require(
                p.kind == "thru_hole"
                and p.number == number
                and p.net == land.net == "GND"
                and p.shape == "circle"
                and p.size == (0.62, 0.62)
                and p.layers == ["*.Cu"]
                and p.drill == (THERMAL_DRILL_MM, THERMAL_DRILL_MM)
                and land.edge_distance(p.xy) <= -max(p.size) / 2,
                f"Unexpected thermal geometry at {part.ref} {p.xy}",
            )


def check_usb_lengths(board: Board) -> None:
    """Measure both plug orientations from J1 to U3, including resistor spans."""
    # A change to the dielectric or copper invalidates the reviewed USB geometry.
    (stack,) = children(children(board.tree, "setup")[0], "stackup")
    layers = {layer[1]: layer for layer in children(stack, "layer")}
    require(
        values(layers["F.Cu"], "thickness") == [0.035]
        and values(layers["dielectric 1"], "thickness") == [0.2104]
        and values(layers["dielectric 1"], "epsilon_r") == [4.4]
        and values(layers["F.Mask"], "thickness") == [0.01524],
        "Recheck USB impedance for the changed L1 to L2 stackup",
    )
    parts = {part.ref: part for part in board.footprints}
    graph: dict[Point, list[tuple[Point, float]]] = defaultdict(list)

    def contact(ref: str, pin: str) -> Point:
        return next(p.xy for p in parts[ref].pads if p.number == pin)

    def connect(a: Point, b: Point) -> None:
        distance = math.dist(a, b)
        graph[a].append((b, distance))
        graph[b].append((a, distance))

    for via in children(board.tree, "via"):
        (net,) = values(via, "net")
        require(net not in USB_DATA, f"Unexpected USB data via on {net}")
    traces = []
    for item in children(board.tree, "segment"):
        (net,) = values(item, "net")
        if net not in USB_DATA:
            continue
        require(
            values(item, "layer") == ["F.Cu"] and values(item, "width") == [0.28],
            f"Expected 0.28 mm top copper for {net}",
        )
        a, b = point_value(item, "start"), point_value(item, "end")
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        require(
            not dx or not dy or math.isclose(dx, dy, abs_tol=1e-6),
            f"Review USB bend on {net} at {a}",
        )
        connect(a, b)
        traces.append((net, a, b))

    # Local placement budget, measured along copper up to the chip-side land.
    for net in ("USB_DP", "USB_DM"):
        span = sum(math.dist(a, b) for n, a, b in traces if n == net)
        require(span <= 4.0, f"Move the {net} series resistor closer to U3")

    # U4 pads 9 and 10 are internally NC. Copper must bridge each pair.
    for pin, opposite in (("1", "10"), ("2", "9")):
        require(
            any(pt == contact("U4", opposite) for pt, _ in graph[contact("U4", pin)]),
            f"Missing straight copper link from U4.{pin} to U4.{opposite}",
        )

    def check_pair(x: float, slope: int, suffix: str = "_CONN") -> None:
        # Perpendicular offsets from y = slope * x, in millimetres.
        lanes = {}
        for net, a, b in traces:
            if min(a[0], b[0]) <= x < max(a[0], b[0]):
                require(
                    math.isclose(b[1] - a[1], slope * (b[0] - a[0]), abs_tol=1e-6)
                    and net not in lanes,
                    f"Unexpected USB trace at {x} mm on {net}",
                )
                lanes[net] = (a[1] - slope * a[0]) / math.hypot(1, slope)
        dp, dm = "USB_DP" + suffix, "USB_DM" + suffix
        require(
            lanes.keys() == {dp, dm}
            and math.isclose(lanes[dm] - lanes[dp], 0.28 + 0.22, abs_tol=1e-6),
            f"Expected a 0.22 mm USB pair gap at {x} mm",
        )

    check_pair(
        (contact("U3", "26")[0] + contact("R14", "2")[0]) / 2, slope=0, suffix=""
    )
    check_pair((contact("R15", "1")[0] + contact("U4", "1")[0]) / 2, slope=1)
    check_pair((contact("U4", "10")[0] + contact("J1", "A7")[0]) / 2, slope=0)
    for ref in ("R15", "R14"):
        connect(contact(ref, "1"), contact(ref, "2"))

    def length(pin: str, chip_pad: str) -> float:
        target = contact("U3", chip_pad)
        pending = [(0.0, contact("J1", pin))]
        visited = set()
        while pending:
            distance, node = heapq.heappop(pending)
            if node == target:
                return distance
            if node in visited:
                continue
            visited.add(node)
            for adjacent, step in graph[node]:
                heapq.heappush(pending, (distance + step, adjacent))
        raise ValueError(f"Cannot trace USB path from J1.{pin} to U3.{chip_pad}")

    for side in ("A", "B"):
        dp, dm = length(side + "6", "26"), length(side + "7", "25")
        require(abs(dp - dm) <= 1.27, f"USB mismatch on {side} exceeds 1.27 mm")
