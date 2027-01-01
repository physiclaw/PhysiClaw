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

# These branches can have several possible origins. Keep the intended
# operating direction explicit, using schematic pins rather than pad indices.
_SOURCE_PINS = {
    "PCW-MC-01": {
        "V12": "Q5.3",
        "Net-(U1-FB)": "R2.2",
        "SOL_GATE": "R21.2",
        "SOL_ENABLE": "R19.2",
        "BOOT_N": "Q2.3",
        "USB_DM_CONN": "U4.4",
        "USB_VBUS_SENSE": "R14.2",
        "USB_DTR_N": "U4.23",
        "USB_RTS_N": "U4.19",
        "USB_BRIDGE_RESET_N": "R13.2",
        "EN_BASE": "R7.2",
        "BOOT_BASE": "R8.2",
        "ESP_RX": "U4.21",
        "ESP_TX": "R5.2",
    },
    "PCW-MC-C3": {
        "V12": "Q4.3",
        "Net-(U1-FB)": "R2.2",
        "SOL_GATE": "R22.2",
        "SOL_ENABLE": "R21.1",
        "BOOT_N": "R6.2",
        "VBUS_BASE": "R7.1",
        "VBUS_N": "Q1.3",
        "USB_PRESENT_N": "R9.2",
        "USB_DM": "R12.2",
    },
    "PCW-MC-R5": {
        "V12": "Q4.3",
        "Net-(U1-FB)": "R2.2",
        "SOL_GATE": "R20.2",
        "SOL_ENABLE": "R19.1",
        "BOOT_N": "R7.2",
        "VBUS_BASE": "R10.1",
        "VBUS_N": "Q1.3",
        "USB_PRESENT_N": "R12.2",
        "USB_DM": "U3.25",
        "VDD_RF": "L2.2",
        "VDD_SPI": "U3.18",
        "XTAL_N": "Y1.3",
        "XTAL_P": "U3.30",
        "XTAL_P_LOAD": "L3.2",
    },
    "PCW-MC-S3": {
        "V12": "Q2.3",
        "Net-(U4-FB)": "R18.2",
        "SOL_GATE": "R27.2",
        "SOL_ENABLE": "R26.2",
        "BOOT_N": "R11.2",
        "USB_DM": "R9.2",
        "VBUS_BASE": "R4.2",
        "USB_PRESENT_N": "Q1.3",
        "JTAG_SEL": "R12.2",
    },
}

# The same controller signals and TMC2209 outputs move to different pins
# or designators on each board. Follow their actual pad nets.
_CONTROLLER_NETS = {
    "ESP_EN",
    "ESP_TX_SRC",
    "TMC_TX",
    "X_STEP",
    "Y_STEP",
    "X_DIR",
    "Y_DIR",
    "ACTUATOR_ARM",
    "DRV_DISABLE_CMD",
    "SOL_CMD",
    "STATUS_ALARM",
    "STATUS_IDLE",
    "STATUS_ALARM_N",
    "STATUS_IDLE_N",
}
_DRIVER_NETS = {
    f"{axis}_{pin}"
    for axis in ("X", "Y")
    for pin in ("A1", "A2", "B1", "B2", "5VOUT", "CPO", "VCP", "SENSE_A", "SENSE_B")
}


_OUTPUTS = {
    "U": {"RESET_SINK", "BUCK_SW", "DRIVERS_DISABLE", "SOL_SAFE"},
    "R": {
        "REV_GATE",
        "POWER_LED_A",
        "ALARM_LED_A",
        "IDLE_LED_A",
        "SOL_OUT_LED_A",
        "TMC_BUS",
        "USB_DM_CONN",
        "USB_DP",
    },
    "C": {"BUCK_BST", "X_CPI", "Y_CPI"},
    "Q": {"SOL_GATE_SINK"},
}


def reference_pins(board: Board) -> dict[str, str]:
    """Pick a consistent origin for each signal on the routing drawing."""
    pins = {
        **_SOURCE_PINS[board.name],
        "V3V3": "L1.2",
        "VIN_RAW": board.ref_on("J", "VIN_RAW") + ".1",
        "VIN_FUSED": "F1.2",
        "USB_VBUS": "J1.A4",
        "USB_CC1": "J1.A5",
        "USB_CC2": "J1.B5",
        "USB_DP_CONN": "J1.B6",
        "SOL_POS": board.ref_on("Q", "SOL_POS") + ".8",
    }
    for fp in board.footprints:
        if fp.ref == "U3":
            outputs = _CONTROLLER_NETS
        elif fp.fields["Value"].startswith("TMC2209"):
            outputs = _DRIVER_NETS
        elif fp.fields["Value"].startswith("SN74LVC1G132"):
            outputs = {"ACT_OE_N"}
        else:
            outputs = _OUTPUTS.get(fp.ref[0], set())
        for pad in fp.pads:
            if pad.net in outputs:
                pins[pad.net] = f"{fp.ref}.{pad.number}"
    return pins


# Follow these branches away from the reset line. On the S3, TP1 sits
# directly between SW1 and U3, so the reset pulse passes through it.
RESET_BRANCHES = {
    "PCW-MC-01": {"TP3.1", "U7.1"},
    "PCW-MC-C3": {"U5.2"},
    "PCW-MC-R5": {"TP2.1", "U5.1"},
    "PCW-MC-S3": {"U5.2"},
}

# Local ground links stop at the edge of the visible copper. Prefer exposed
# ground pads and lands tied to return vias. With two returns, illustrate one.
_DRIVER_RETURNS = ("U8.29", "U9.29", "U8.10", "U9.10")
GROUND_RETURNS = {
    "PCW-MC-01": (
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
    ),
    "PCW-MC-C3": (*_DRIVER_RETURNS, "U1.1", "U4.3", "U3.14", "U3.52"),
    "PCW-MC-R5": (*_DRIVER_RETURNS, "U1.1", "U4.3"),
    "PCW-MC-S3": (*_DRIVER_RETURNS, "U4.1", "U2.3", "R28.2"),
}


# Direction anchors for short supply runs between two plane contacts.
# False starts at the feed, True travels toward the load.
LOCAL_SUPPLY_PINS = dict.fromkeys(
    ("PCW-MC-C3", "PCW-MC-R5"),
    (("C6.1", False), ("D6.1", False), ("Q3.3", True), ("Q3.2", True)),
)


@dataclass(frozen=True)
class Flow:
    reverse: bool
    offset: float


def _reference(
    net: str,
    pins: Mapping[str, str],
    vias: tuple[str, ...],
    sources: Mapping[str, str],
    board: str,
) -> tuple[tuple[str, ...], bool]:
    """Choose the contacts to measure from and whether pulses travel toward them."""

    def contacts(pin: str) -> tuple[str, ...]:
        return tuple(key for key, name in pins.items() if name == pin)

    if net == "GND":
        if vias:
            return vias, True
        target = next(
            (pin for pin in GROUND_RETURNS[board] if pin in pins.values()), ""
        )
        if len(pins) == 1:
            # The solenoid base pull-down has a short link to its pad centre.
            return tuple(pins), target.startswith("R")
        return contacts(target), True

    roots = contacts(sources[net])
    if net in {"V12", "V3V3"}:
        if roots or vias:
            return roots or vias, False
        for pin, returning in LOCAL_SUPPLY_PINS.get(board, ()):
            if local := contacts(pin):
                return local, returning
        return (), False
    return roots, net in {"USB_DM_CONN", "ESP_EN"}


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
    sources = reference_pins(board)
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
        roots, returning = _reference(net, pins, vias, sources, board.name)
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
            if net == "ESP_EN" and any(
                pins.get(key) in RESET_BRANCHES[board.name] for key in routes[i].ends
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
