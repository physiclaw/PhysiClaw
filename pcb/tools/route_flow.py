"""Illustrate one operating direction on each visible copper branch."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import combinations
from math import dist

from pcb.tools.board_routes import Route, pad_id
from pcb.tools.kicad_board import Board, Point

type _Node = tuple[str, Point]  # Net and position distinguish crossing traces.

# Schematic reference and pin, never a KiCad pad index. Follow commands on
# bidirectional links, switch turn-on for gate controls and drive toward motors.
REFERENCE_PINS = {
    "V12": "Q5.3",
    "V3V3": "L1.2",
    "VIN_RAW": "J3.1",
    "VIN_FUSED": "F1.2",
    "REV_GATE": "R30.1",
    "BUCK_SW": "U1.2",
    "BUCK_BST": "C1.1",
    "Net-(U1-FB)": "R2.2",
    "POWER_LED_A": "R11.2",
    "RESET_SINK": "U2.2",
    "ESP_EN": "U3.3",  # Reset controls converge on the ESP32 EN input.
    "EN_BASE": "R7.2",
    "BOOT_BASE": "R8.2",
    "BOOT_N": "Q2.3",
    "ESP_TX_SRC": "U3.35",
    "ESP_TX": "R5.2",
    "ESP_RX": "U4.21",
    "USB_DTR_N": "U4.23",
    "USB_RTS_N": "U4.19",
    "USB_BRIDGE_RESET_N": "R13.2",
    "USB_VBUS": "J1.A4",
    "USB_VBUS_SENSE": "R14.2",
    "USB_CC1": "J1.A5",
    "USB_CC2": "J1.B5",
    "USB_DP_CONN": "J1.B6",
    "USB_DM_CONN": "U4.4",  # Work back from the receiver to both connector pins.
    "TMC_TX": "U3.28",
    "TMC_BUS": "R34.2",
    "X_STEP": "U3.10",
    "X_DIR": "U3.11",
    "Y_STEP": "U3.33",
    "Y_DIR": "U3.36",
    "ACTUATOR_ARM": "U3.12",
    "ACT_OE_N": "U7.4",
    "DRV_DISABLE_CMD": "U3.16",
    "DRIVERS_DISABLE": "U8.4",
    "SOL_CMD": "U3.8",
    "SOL_SAFE": "U6.4",
    "SOL_ENABLE": "R19.2",
    "SOL_GATE_SINK": "Q3.3",
    "SOL_GATE": "R21.2",
    "SOL_POS": "Q4.8",
    "STATUS_ALARM": "U3.31",
    "STATUS_IDLE": "U3.30",
    "SOL_OUT_LED_A": "R18.2",
    "ALARM_LED_A": "R27.2",
    "IDLE_LED_A": "R29.2",
    "X_CPI": "C27.2",
    "Y_CPI": "C34.2",
}

# R5 overrides the pins that differ and adds the native USB and crystal nets.
R5_PINS = {
    **REFERENCE_PINS,
    "V12": "Q4.3",
    "POWER_LED_A": "R3.2",
    "ESP_EN": "U3.7",
    "BOOT_N": "R7.2",
    "USB_DM_CONN": "R15.1",
    "USB_DP": "R14.2",
    "USB_DM": "U3.25",
    "VBUS_BASE": "R10.1",
    "VBUS_N": "Q1.3",
    "USB_PRESENT_N": "R12.2",
    "TMC_TX": "U3.13",
    "TMC_BUS": "R6.2",
    "X_STEP": "U3.4",
    "X_DIR": "U3.9",
    "Y_STEP": "U3.16",
    "Y_DIR": "U3.10",
    "ACTUATOR_ARM": "U3.5",
    "ACT_OE_N": "U5.4",
    "DRV_DISABLE_CMD": "U3.6",
    "DRIVERS_DISABLE": "U7.4",
    "SOL_ENABLE": "R19.1",
    "SOL_GATE_SINK": "Q2.3",
    "SOL_GATE": "R20.2",
    "SOL_POS": "Q3.8",
    "STATUS_ALARM_N": "U3.14",
    "STATUS_IDLE_N": "U3.27",
    "ALARM_LED_A": "R28.2",
    "IDLE_LED_A": "R9.2",
    "X_CPI": "C32.2",
    "Y_CPI": "C38.2",
    "VDD_RF": "L2.2",
    "VDD_SPI": "U3.18",
    "XTAL_N": "Y1.3",
    "XTAL_P": "U3.30",
    "XTAL_P_LOAD": "L3.2",
}
for axis, driver, r5_driver in (("X", "U9", "U8"), ("Y", "U10", "U9")):
    for signal, pin in (
        ("A1", 24),
        ("A2", 21),
        ("B1", 26),
        ("B2", 1),
        ("5VOUT", 8),
        ("CPO", 4),
        ("VCP", 6),
        ("SENSE_A", 23),
        ("SENSE_B", 27),
    ):
        REFERENCE_PINS[f"{axis}_{signal}"] = f"{driver}.{pin}"
        R5_PINS[f"{axis}_{signal}"] = f"{r5_driver}.{pin}"

# Local ground links stop at the edge of the visible copper. Prefer exposed
# ground pads and lands tied to return vias. With two returns, illustrate one.
GROUND_RETURNS = (
    "U9.29",
    "U10.29",
    "U9.10",
    "U10.10",
    "U1.1",
    "U4.2",
    "U5.3",
    "R17.2",
    "C14.2",
    "C3.2",
    "C12.2",
    "C10.2",
    "U8.29",
    "U8.10",
    "U4.3",
    "C6.2",
)


@dataclass(frozen=True)
class Flow:
    reverse: bool
    offset: float


def _reference(
    net: str, pins: Mapping[str, str], vias: tuple[str, ...], sources: Mapping[str, str]
) -> tuple[tuple[str, ...], bool]:
    """Choose the contacts to measure from and whether pulses travel toward them."""

    def contacts(pin: str) -> tuple[str, ...]:
        return tuple(key for key, name in pins.items() if name == pin)

    if net == "GND":
        if vias:
            return vias, True
        if len(pins) == 1:
            # Only R17's internal link runs toward the pad centre.
            return tuple(pins), "R17.2" in pins.values()
        target = next((pin for pin in GROUND_RETURNS if pin in pins.values()), "")
        return contacts(target), True

    roots = contacts(sources[net])
    if net not in {"V12", "V3V3"}:
        return roots, net in {"USB_DM_CONN", "ESP_EN"}
    if roots or vias or net == "V3V3":
        return roots or vias, False

    # Short 12 V branches on a pour run from a feed or toward the load.
    for pin, returning in (
        ("C6.1", False),
        ("D6.1", False),
        ("Q3.3", True),
        ("Q3.2", True),
    ):
        if roots := contacts(pin):
            return roots, returning
    return (), False


def _distances(
    graph: Mapping[Point, Sequence[tuple[Point, float]]],
    queue: list[tuple[float, Point]],
) -> dict[Point, float]:
    """Shortest copper distance to any reference pad or via."""
    heapify(queue)
    distances = {}
    while queue:
        distance, xy = heappop(queue)
        if xy in distances:
            continue
        distances[xy] = distance
        for other, length in graph[xy]:
            if other not in distances:
                heappush(queue, (distance + length, other))
    return distances


def route_flows(
    board: Board, routes: Sequence[Route], connections: Mapping[int, int]
) -> dict[int, Flow]:
    sources = R5_PINS if board.name == "PCW-MC-R5" else REFERENCE_PINS
    pads = {
        pad_id(fp.ref, i): (f"{fp.ref}.{pad.number}", pad.xy)
        for fp in board.footprints
        for i, pad in enumerate(fp.pads)
    }
    groups = defaultdict(list)
    for i, connection in connections.items():
        groups[connection].append(i)
    flows = {}
    for indices in groups.values():
        net = routes[indices[0]].net
        # Keep distinct landing points inside the same pad. Collapsing a pad
        # to one vertex loses the direction of short runs across its surface.
        tips = defaultdict(set)
        graph = defaultdict(list)
        for i in indices:
            route = routes[i]
            a, b = route.tips
            graph[a].append((b, route.length))
            graph[b].append((a, route.length))
            for contact, point in route.contact_points():
                tips[contact].add(point)
        for points in tips.values():
            for a, b in combinations(points, 2):
                length = dist(a, b)
                graph[a].append((b, length))
                graph[b].append((a, length))

        pins = {key: pads[key][0] for key in tips if key in pads}
        vias = tuple(key for key in tips if key.startswith("via-"))
        roots, returning = _reference(net, pins, vias, sources)
        if not roots:
            raise ValueError(f"No direction for {net} at {pins}")

        distances = _distances(
            graph,
            [
                (dist(pads[key][1], xy) if key in pads else 0.0, xy)
                for key in roots
                for xy in tips[key]
            ],
        )
        for i in indices:
            a, b = routes[i].tips
            # Equal-distance links between parallel feeds have no preferred
            # direction. Keep their illustration independent of drawing order.
            reverse = ((distances[a], a) > (distances[b], b)) != returning
            # Reset sources converge on U3. The probe and interlock are
            # receivers, so follow those branches away from the reset line.
            if net == "ESP_EN" and any(
                pins.get(key, "").startswith("TP") or pins.get(key) in {"U7.1", "U5.1"}
                for key in routes[i].ends
            ):
                reverse = not reverse
            offset = distances[b if reverse else a]
            flows[i] = Flow(reverse, -offset if returning else offset)
    return align_phases(routes, flows)


def align_phases(routes: Sequence[Route], flows: Mapping[int, Flow]) -> dict[int, Flow]:
    """Make pulses meet at each junction, even across separately selectable runs."""
    # Nearest-source distances give directions, but not the time of arrival
    # when several vias feed a branch. Walk the directed lengths both ways
    # from one timing reference per connected set of visible copper.
    links: defaultdict[_Node, list[tuple[_Node, float]]] = defaultdict(list)
    starts: dict[int, _Node] = {}
    for i, route in enumerate(routes):
        a, b = route.tips
        if flows[i].reverse:
            a, b = b, a
        start, end = (route.net, a), (route.net, b)
        starts[i] = start
        links[start].append((end, route.length))
        links[end].append((start, -route.length))

    phases: dict[_Node, float] = {}
    for i, start in starts.items():
        if start in phases:
            continue
        phases[start] = flows[i].offset
        pending = [start]
        while pending:
            point = pending.pop()
            for other, delta in links[point]:
                if other not in phases:
                    phases[other] = phases[point] + delta
                    pending.append(other)
    return {i: Flow(flow.reverse, phases[starts[i]]) for i, flow in flows.items()}
