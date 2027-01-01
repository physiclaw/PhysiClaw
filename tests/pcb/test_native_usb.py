"""Full-speed USB routing on the boards with ESP32 native USB."""

import heapq
import json
import math
from collections import defaultdict

import pytest

from pcb.build import ROOT
from pcb.tools.board_data import pad_center, require
from pcb.tools.kicad_board import Board, Point, children, point_value, values
from tests.pcb.r5_planes import USB_DATA
from tests.pcb.usb_impedance import check_stackup

# Index of the last coupled segment and the point where it widens.
S3_TRANSITIONS = {"USB_DM": (2, (116.11, 66.715)), "USB_DP": (1, (115.85, 67.34))}


@pytest.mark.parametrize(
    "name,esd,dm_resistor,dp_resistor,dm_pad,dp_pad",
    [
        ("PCW-MC-C3", "U4", "R12", "R11", "26", "27"),
        ("PCW-MC-R5", "U4", "R15", "R14", "25", "26"),
        ("PCW-MC-S3", "U2", "R9", "R10", "13", "14"),
    ],
)
def test_usb_lengths(name, esd, dm_resistor, dp_resistor, dm_pad, dp_pad, load_board):
    """Measure both plug orientations from J1 to U3, including resistor spans."""
    board: Board = load_board(name)
    check_stackup(board, "F")
    parts = board.by_ref
    graph: dict[Point, list[tuple[Point, float]]] = defaultdict(list)

    def contact(ref: str, pin: str) -> Point:
        return pad_center(parts[ref], pin)

    def connect(a: Point, b: Point) -> None:
        distance = math.dist(a, b)
        graph[a].append((b, distance))
        graph[b].append((a, distance))

    for via in children(board.tree, "via"):
        (net,) = values(via, "net")
        require(net not in USB_DATA, f"Unexpected USB data via on {net}")
    traces = []
    for layer, net, start, end, actual_width in board.tracks:
        if net not in USB_DATA:
            continue
        a, b = sorted((start, end))
        width = 0.28
        if name == "PCW-MC-S3":
            # The separated traces lose edge coupling and need extra width.
            _, (split_x, _) = S3_TRANSITIONS[net.removesuffix("_CONN")]
            if a[0] >= split_x:
                width = 0.36
            else:
                assert b[0] <= split_x, f"Missing USB width transition on {net}"
        require(
            layer == "F.Cu" and actual_width == width,
            f"Expected {width} mm top copper for {net} at {a}",
        )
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
        limit = 2.5 if name == "PCW-MC-S3" else 4.0
        require(span <= limit, f"Move the {net} series resistor closer to U3")

    # ESD array pads 9 and 10 are internally NC. Copper must bridge each pair.
    for pin, opposite in (("1", "10"), ("2", "9")):
        require(
            any(pt == contact(esd, opposite) for pt, _ in graph[contact(esd, pin)]),
            f"Missing straight copper link from {esd}.{pin} to {esd}.{opposite}",
        )

    def check_pair(x: float, slope: int, suffix: str = "_CONN") -> None:
        # Perpendicular offsets from y = slope * x, in millimetres.
        lanes = {}
        for net, a, b in traces:
            if a[0] <= x < b[0]:
                require(
                    math.isclose(b[1] - a[1], slope * (b[0] - a[0]), abs_tol=1e-6)
                    and net not in lanes,
                    f"Unexpected USB trace at {x} mm on {net}",
                )
                lanes[net] = (a[1] - slope * a[0]) / math.hypot(1, slope)
        dp, dm = "USB_DP" + suffix, "USB_DM" + suffix
        # The S3 port faces left, so D− runs above D+ in this top view.
        pitch = -0.50 if name == "PCW-MC-S3" else 0.50
        require(
            lanes.keys() == {dp, dm}
            and math.isclose(lanes[dm] - lanes[dp], pitch, abs_tol=1e-6),
            f"Expected a 0.22 mm USB pair gap at {x} mm",
        )

    if name in {"PCW-MC-C3", "PCW-MC-R5"}:
        check_pair((contact(dm_resistor, "1")[0] + contact(esd, "1")[0]) / 2, slope=1)
    if name == "PCW-MC-C3":
        # MINI-1 lands are on 0.8 mm centres. Both fans leave U3 straight
        # before splaying to the resistor pitch, then couple towards U4.
        for net, pad, ref in (
            ("USB_DM", dm_pad, dm_resistor),
            ("USB_DP", dp_pad, dp_resistor),
        ):
            (entry, bend), diagonal, (turn, end) = sorted(
                (a, b) for n, a, b in traces if n == net
            )
            assert entry == contact("U3", pad) and end == contact(ref, "2")
            assert diagonal == (bend, turn) and bend[1] != turn[1]
            assert entry[1] == bend[1] and turn[1] == end[1]
            assert math.dist(entry, bend) >= 0.4
    elif name == "PCW-MC-R5":
        check_pair(
            (contact("U3", dp_pad)[0] + contact(dp_resistor, "2")[0]) / 2,
            slope=0,
            suffix="",
        )
    else:
        # D− turns first. D+ continues along the same diagonal pitch until
        # it reaches its own resistor row. Neither lane needs a second jog.
        check_pair(111.5, slope=0)
        check_pair(114.0, slope=1)
        check_pair(115.8, slope=1)
        for pin, ref, chip_pin in (
            ("2", dm_resistor, dm_pad),
            ("1", dp_resistor, dp_pad),
        ):
            pad = next(p for p in parts["U3"].pads if p.number == chip_pin)
            start = contact(esd, pin)
            approach = sorted(
                (a, b)
                for n, a, b in traces
                if n == pad.net + "_CONN" and a[0] >= start[0]
            )
            # Check the transition and merge only its two collinear tracks.
            i, split = S3_TRANSITIONS[pad.net]
            (left, before), (after, right) = approach[i : i + 2]
            assert before == after == split
            assert math.dist(left, split) + math.dist(split, right) == pytest.approx(
                math.dist(left, right), abs=1e-6
            )
            approach[i : i + 2] = [(left, right)]
            (entry, bend), (a, b), (turn, end) = approach
            assert entry == start and end == contact(ref, "1")
            assert entry[1] == bend[1] and bend == a
            assert b[1] > a[1] and b == turn and turn[1] == end[1]

            # The 0603 rows are wider apart than the U3 pins. Verify a full
            # width landing and count the offset inside the pad in the skew.
            ((source, tip),) = ((a, b) for n, a, b in traces if n == pad.net)
            assert source == contact(ref, "2")
            assert end[1] == source[1] == tip[1] and tip[0] == pad.xy[0]
            assert pad.edge_distance(tip) <= -0.18
            connect(tip, pad.xy)
    check_pair((contact(esd, "10")[0] + contact("J1", "A7")[0]) / 2, slope=0)
    for ref in (dm_resistor, dp_resistor):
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
        dp, dm = length(side + "6", dp_pad), length(side + "7", dm_pad)
        require(abs(dp - dm) <= 1.27, f"USB mismatch on {side} exceeds 1.27 mm")


@pytest.mark.parametrize("project", ["PCW-MC-C3", "PCW-MC-R5", "PCW-MC-S3"])
def test_usb_netclass_dimensions(project):
    path = ROOT / project / "kicad" / f"{project}.kicad_pro"
    settings = json.loads(path.read_bytes())["net_settings"]
    classes = {row["name"]: row for row in settings["classes"]}
    for net in USB_DATA:
        (name,) = settings["netclass_assignments"][net]
        row = classes[name]
        separated = project == "PCW-MC-S3" and not net.endswith("_CONN")
        width, gap = (0.36, 1.34) if separated else (0.28, 0.22)
        assert row["track_width"] == row["diff_pair_width"] == width
        assert row["diff_pair_gap"] == gap


def test_s3_usb_center_ground_stitch(load_board):
    board = load_board("PCW-MC-S3")
    # L1 copper between the widely separated lanes needs a local ground tie.
    assert any(
        values(v, "net") == ["GND"] and point_value(v, "at") == (118.75, 67.565)
        for v in children(board.tree, "via")
    )
