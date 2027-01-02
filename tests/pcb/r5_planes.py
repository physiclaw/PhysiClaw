"""Check reference planes and ground connections after KiCad refills the R5 board."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from itertools import combinations

from shapely import (
    LineString,
    Point,
    Polygon,
    box,
    get_parts,
    line_merge,
    shortest_line,
    union_all,
)
from shapely.geometry.base import BaseGeometry

from pcb.tools.board_data import require
from pcb.tools.kicad_board import Board, Pad, children, point_value, values

# Project layout target, measured centre to centre on this four-layer board.
THERMALS = {"U3": ("33", 9), "U8": ("29", 16), "U9": ("29", 16)}
MAX_STITCH_MM = 2.0
MAX_SIGNAL_STITCH_MM = 1.5
PHASES = {f"{axis}_{coil}{end}" for axis in "XY" for coil in "AB" for end in "12"}
R5_PHASE_WIDTH_MM = 0.70
PAIRED_RETURNS = {"R32", "R33", "R35", "R36", "U1", "C6"}
RETURN_WIDTH_MM = 0.35
MOTION = {"X_STEP", "X_DIR", "Y_STEP", "Y_DIR", "DRV_DISABLE_CMD", "DRIVERS_DISABLE"}
REAR_SIGNALS = PHASES | {"X_STEP", "X_DIR", "DRV_DISABLE_CMD", "SOL_SAFE", "TMC_BUS"}
CLOCK = {"XTAL_P", "XTAL_P_LOAD", "XTAL_N"}
USB_DATA = {"USB_DM", "USB_DP", "USB_DM_CONN", "USB_DP_CONN"}
CONTROLS = MOTION | {
    "ESP_EN",
    "ACTUATOR_ARM",
    "ACT_OE_N",
    "SOL_CMD",
    "SOL_SAFE",
    "BOOT_N",
    "TMC_BUS",
    "TMC_TX",
}


# Supply bypasses and the EN filter with direct ground vias. C29/C36 return
# along dedicated traces to the driver exposed pads, checked separately.
BYPASS = {
    "U1": {3: "C2"},
    "U2": {3: "C7"},
    "U3": {
        2: "C15",
        3: "C16",
        7: "C8",
        11: "C19",
        17: "C18",
        18: "C17",
        31: "C14",
        32: "C13",
    },
    "U5": {5: "C23"},
    "U6": {5: "C24"},
    "U7": {5: "C25"},
    "U8": {15: "C28", 22: "C27", 28: "C31"},
    "U9": {15: "C35", 22: "C34", 28: "C37"},
}


type Stitches = dict[str, list[tuple[float, float]]]


def _direct_returns(
    board: Board, stitches: list[Point]
) -> Iterator[tuple[str, Point, Point]]:
    """Find explicit pad-to-via tracks, excluding nearby unrelated stitches."""
    by_end = {(p.x, p.y): p for p in stitches}
    links = []
    for layer, net, a, b, _ in board.tracks:
        if net == "GND" and layer == "F.Cu":
            for start, end in ((a, b), (b, a)):
                if end in by_end:
                    links.append((start, by_end[end]))

    parts = board.by_ref
    caps = {cap for pins in BYPASS.values() for cap in pins.values()}
    for ref in sorted(caps | PAIRED_RETURNS):
        (pad,) = [p for p in parts[ref].pads if p.net == "GND"]
        attached = {
            via
            for start, via in links
            if pad.edge_distance(start) <= 0
            and via.distance(Point(pad.xy)) <= MAX_STITCH_MM
        }
        minimum = 1 if ref in caps else 2
        require(
            len(attached) >= minimum, f"Expected {minimum} direct ground vias at {ref}"
        )
        for via in sorted(attached, key=lambda p: (p.x, p.y)):
            yield ref, Point(pad.xy), via


def _check_bypass(
    board: Board,
    links: dict[str, list[Point]],
    ground: BaseGeometry,
) -> None:
    """Guard the reviewed placement. Pad distances are not electrical lengths."""
    pads = {(f.ref, p.number): p for f in board.footprints for p in f.pads}
    for ref, pins in BYPASS.items():
        for pin, cap in pins.items():
            ic, supply = pads[ref, str(pin)], pads[cap, "1"]
            span = Point(ic.xy).distance(Point(supply.xy))
            # Board-specific limits in mm, not manufacturer specifications.
            limit = 2.0 if ref == "U1" else 3.25
            require(
                ic.net == supply.net and span <= limit,
                f"Check {cap} bypass for {ref}.{pin} ({span:.3f} mm)",
            )
    require(
        set(links["C15"]).isdisjoint(links["C16"]),
        "Give each VDD3P3 capacitor its own ground via",
    )
    # Require a straight strip of L2 copper between real U1 and C2 vias.
    paths = [LineString([a, b]) for a in links["U1"] for b in links["C2"]]
    clear = [path.length for path in paths if ground.covers(path.buffer(0.5))]
    require(clear and min(clear) <= 3.5, "Check the C2 to U1 input ground loop")


def check_5vout(
    board: Board,
    tracks: BaseGeometry,
    top: BaseGeometry,
    ground_vias: list[tuple[Point, float]],
    capacitors: Mapping[str, str],
) -> None:
    """Keep each TMC2209 regulator return separate up to the grounded MS2 pin."""
    parts = board.by_ref
    for driver, cap in capacitors.items():
        (land,) = [
            p
            for p in parts[driver].pads
            if p.number == "29" and p.kind == "smd" and p.on_layer("F.Cu")
        ]
        (ms2,) = [p for p in parts[driver].pads if p.number == "10"]
        (pad,) = [p for p in parts[cap].pads if p.net == "GND"]
        direct = shortest_line(Point(pad.xy), box(*land.bounds(land.size)))
        # Check explicit tracks so the fill or a narrow pin cannot hide a neck.
        require(
            tracks.covers(direct.buffer(0.175 - 1e-6, cap_style="flat")),
            f"Keep a direct 0.35 mm return from {cap} to the {driver} exposed pad",
        )
        branch = shortest_line(Point(pad.xy), box(*ms2.bounds(ms2.size)))
        core = box(*pad.bounds(pad.size, -pad.radius))
        copper = core.buffer(pad.radius) if pad.radius else core
        private = branch.buffer(0.175, cap_style="flat").union(copper)
        require(
            private.disjoint(top)
            and all(private.distance(at) > r for at, r in ground_vias),
            f"Keep the {cap} 5VOUT return free of other ground connections",
        )


def _return_stitches(
    net: str,
    endpoints: list[tuple[str, str, Point, Polygon]],
    stitches: Mapping[Point, Polygon],
    corridor: BaseGeometry,
    rear: BaseGeometry,
    l2_ground: BaseGeometry,
    l3_ground: BaseGeometry,
) -> list[Point]:
    """Use the same ordinary through via on both references at each endpoint."""
    half = RETURN_WIDTH_MM / 2
    options = []
    for kind, _, at, opening in endpoints:
        limit = MAX_SIGNAL_STITCH_MM if kind == "Signal via" else MAX_STITCH_MM
        reachable = {}
        for post, land in stitches.items():
            distance = at.distance(post)
            if distance > limit or not l3_ground.covers(land):
                continue
            # Stop the round end of the test strip at the antipad boundary.
            path = LineString([at, post]).difference(opening.buffer(half + 0.01))
            strip = path.buffer(half)
            if not path.is_empty and all(
                plane.covers(strip) for plane in (l2_ground, l3_ground, rear)
            ):
                reachable[post] = distance
        require(
            reachable,
            f"{net} at {at} needs a ground via within {limit} mm with clear "
            "access on L2, L3 and L4",
        )
        options.append(reachable)
    candidates = []
    for region in get_parts(corridor):
        if region.geom_type != "Polygon":
            continue
        choices = [
            min(
                (p for p in costs if region.covers(p)),
                key=costs.__getitem__,
                default=None,
            )
            for costs in options
        ]
        if all(choices):
            candidates.append([p for p in choices if p is not None])
    require(candidates, f"{net} has no continuous local ground return between its ends")
    return min(
        candidates,
        key=lambda posts: sum(
            costs[p] for costs, p in zip(options, posts, strict=True)
        ),
    )


def _check_widths(
    board: Board,
    routes: dict[str, list[tuple[str, LineString, float]]],
) -> None:
    """Keep each signal uniform through vias and each supply run uniform to a pad."""
    # Only the LED feed and VBUS detector may use thin traces on these nets.
    taps = {"SOL_POS": (1.20, {"D3", "R18"}), "USB_VBUS": (0.30, {"J1", "R11"})}
    for net, (main_width, ends) in taps.items():
        runs = routes[net]
        branch = line_merge(union_all([line for _, line, w in runs if w == 0.20]))
        require(
            {w for _, _, w in runs} == {main_width, 0.20}
            and isinstance(branch, LineString),
            f"Keep {net} at {main_width} mm with one 0.20 mm branch",
        )
        contacts = {
            part.ref
            for part in board.footprints
            for pad in part.pads
            if pad.net == net
            and any(
                pad.edge_distance((x, y)) <= 0
                for x, y in (branch.coords[0], branch.coords[-1])
            )
        }
        require(contacts == ends, f"Check the {net} branch endpoints: {contacts}")

    # SN74LVC1G132 and SN74LVC1G125, section 8.4.1.
    logic_signals = {
        pad.net
        for part in board.footprints
        if part.ref in {"U5", "U6", "U7"}
        for pad in part.pads
        if pad.net not in {"V3V3", "GND"}
    }
    for net, runs in sorted(routes.items()):
        front = {w for layer, _, w in runs if layer == "F.Cu"}
        rear = {w for layer, _, w in runs if layer == "B.Cu"}
        if net in PHASES:
            require(
                rear == {R5_PHASE_WIDTH_MM},
                f"Keep {net} at {R5_PHASE_WIDTH_MM:.2f} mm on L4",
            )
        elif net in {"V12", "V3V3", "GND"} or net in taps:
            pads = [p for f in board.footprints for p in f.pads if p.net == net]
            # Include T junctions in the middle of a segment. A supply and
            # its sense lead can legitimately meet at the same component pad.
            for (la, a, wa), (lb, b, wb) in combinations(runs, 2):
                if wa == wb or la != lb or not a.intersects(b):
                    continue
                joint = a.intersection(b)
                require(
                    isinstance(joint, Point)
                    and any(
                        p.on_layer(la) and p.edge_distance((joint.x, joint.y)) <= 0
                        for p in pads
                    ),
                    f"{net} changes width from {wa} to {wb} mm at {joint} on {la}",
                )
        else:
            widths = front | rear
            require(len(widths) == 1, f"Inconsistent widths on {net}: {sorted(widths)}")
            if net in logic_signals:
                require(
                    0.2032 <= min(widths) <= 0.3048,
                    f"Keep {net} within TI's recommended 8–12 mil trace width",
                )


def _check_power_paths(board: Board, planes: Mapping[str, BaseGeometry]) -> None:
    """Check the local supply feeds and their shared L3 copper, before drilling."""
    (stack,) = children(children(board.tree, "setup")[0], "stackup")
    thickness = {z[1]: values(z, "thickness", []) for z in children(stack, "layer")}
    require(
        all(
            thickness[name] == [value]
            for name, value in (
                ("F.Cu", 0.035),
                ("dielectric 1", 0.2104),
                ("In1.Cu", 0.0152),
                ("dielectric 2", 1.065),
                ("In2.Cu", 0.0152),
            )
        ),
        "Update the power model for the changed L1 to L3 stackup",
    )
    pads = {
        f"{part.ref}.{pad.number}": Point(pad.xy)
        for part in board.footprints
        for pad in part.pads
        if pad.net in {"V12", "V3V3"}
    }
    # A connected polygon may narrow to a sliver between return regions.
    # A disk of this diameter must be able to travel from the source to
    # each destination, including the U9 MS1 strap.
    for net, source, width in (("V12", "Q4.2", 1.45), ("V3V3", "C4.1", 1.30)):
        # Include both C34 feed vias beyond the R35 ground returns.
        radius = width / 2
        paths = planes[net].buffer(-radius)
        core = max(get_parts(paths), key=lambda p: p.area)
        sites = [
            (Point(point_value(v, "at")), values(v, "drill")[0])
            for v in children(board.tree, "via")
            if values(v, "net") == [net]
        ]

        def local(
            pin: str, distance: float, candidates: list[tuple[Point, float]] = sites
        ) -> list[float]:
            return [d for pt, d in candidates if pt.distance(pads[pin]) <= distance]

        feeds = local(source, 3.2)
        require(feeds, f"Missing {net} source vias")
        for pt, _ in sites:
            require(
                pt.distance(core) <= radius,
                f"Check {width:.2f} mm L3 {net} path at {pt}",
            )
        if net == "V3V3":
            require(sum(d >= 0.4 for d in feeds) >= 2, "Check L1 output vias at C4/C5")
            continue
        # A wide path around the bottom of U8 can mask a pinch above it.
        # Restrict the disk centre to the band between R31 and U8.
        cross = paths.intersection(box(116, 78, 123, 83.45))
        require(
            any(p.bounds[0] <= 117 and p.bounds[2] >= 122.5 for p in get_parts(cross)),
            f"Keep a {width:.2f} mm L3 V12 path across C28 above U8",
        )
        require(
            len(feeds) >= 5 and sum(d >= 0.4 for d in feeds) >= 2,
            "Check Q4 source vias",
        )
        for pin in ("C27.1", "C34.1"):
            require(len(local(pin, 1.2)) >= 2, f"Check paired motor VS vias at {pin}")
        for pin in ("U1.3", "U8.28", "U9.28"):
            require(
                any(d >= 0.4 for d in local(pin, 1.5)),
                f"Check 0.40 mm supply via at {pin}",
            )


def filled_copper(board: Board, layer: str, net: str) -> BaseGeometry:
    # KiCad encodes internal cutouts by retracing edges to the outer contour.
    return union_all(
        [
            Polygon([(x, y) for _, x, y in values(fill, "pts")]).buffer(0)
            for zone in children(board.tree, "zone")
            if values(zone, "net", []) == [net]
            for fill in children(zone, "filled_polygon")
            if values(fill, "layer") == [layer]
        ]
    )


def via_opening(net: str, at: Point, radius: float, phase_width: float) -> Polygon:
    """Include the wider motor trace at the via exit and 0.21 mm clearance."""
    if net in PHASES:
        radius = max(radius, phase_width / 2)
    return at.buffer(radius + 0.21)


def pad_opening(pad: Pad) -> Polygon:
    core = box(*pad.bounds(pad.size, -pad.radius))
    return core.buffer(pad.radius + 0.21)


def via_lands(board: Board) -> dict[str, list[tuple[Point, float]]]:
    """Group through-via centres and copper radii by net."""
    vias = defaultdict(list)
    for via in children(board.tree, "via"):
        (net,) = values(via, "net")
        require(
            values(via, "layers") == ["F.Cu", "B.Cu"], f"Review partial via on {net}"
        )
        vias[net].append((Point(point_value(via, "at")), values(via, "size")[0] / 2))

    return vias


def check_motor_feed(
    board: Board, refs: tuple[str, str], vias: list[tuple[Point, float]]
) -> list[Point]:
    """Keep a 2 mm front supply path where the L3 motor returns displace V12."""
    feed = filled_copper(board, "F.Cu", "V12")
    require(isinstance(feed, Polygon), "Keep a continuous L1 motor supply pour")
    bulk = []
    for ref in refs:
        (pad,) = (p for p in board.by_ref[ref].pads if p.net == "V12")
        require(
            pad.number == "1" and pad.kind == "thru_hole", f"Check {ref} supply pad"
        )
        bulk.append(Point(pad.xy))
    require(
        any(all(path.covers(p) for p in bulk) for path in get_parts(feed.buffer(-1))),
        f"Keep a 2 mm V12 path between {refs[0]} and {refs[1]} on L1",
    )
    posts = [at for at, r in vias if feed.covers(at.buffer(r))]
    require(len(posts) >= 13, "Check the V12 connections between L1 and L3")
    return posts


def check_planes(board: Board) -> Stitches:
    """Check plane connections and projected signal paths, independent of DRC."""
    planes = {}
    for net, layer in (("GND", "In1.Cu"), ("V12", "In2.Cu"), ("V3V3", "In2.Cu")):
        area = filled_copper(board, layer, net)
        require(
            isinstance(area, Polygon) and not area.is_empty,
            f"Expected one continuous {net} pour on {layer}",
        )
        planes[net] = area
    l3_ground = filled_copper(board, "In2.Cu", "GND")
    top = filled_copper(board, "F.Cu", "GND")
    rear = filled_copper(board, "B.Cu", "GND")
    spreaders = {"L2": planes["GND"], "L3": l3_ground, "L4": rear}
    thermal_posts = {}
    for part in board.footprints:
        for pad in part.pads:
            if pad.kind == "thru_hole" and pad.net in planes:
                point = Point(pad.xy)
                require(
                    planes[pad.net].covers(point),
                    f"{part.ref}.{pad.number} misses the {pad.net} plane",
                )
                if part.ref in THERMALS:
                    thermal_posts[point] = f"{part.ref}.{pad.number}"
                    # A centre point inside the fill does not rule out a
                    # cutout next to the barrel or a thermal relief.
                    ring = point.buffer(pad.size[0] / 2)
                    require(
                        pad.net == "GND" and top.covers(ring),
                        f"{part.ref} thermal hole at {pad.xy} needs solid L1 ground",
                    )
        if part.ref in THERMALS:
            # The complete via lands are inside the exposed pad (thermal_holes).
            (ep,) = [
                p
                for p in part.pads
                if p.kind == "smd"
                and p.on_layer("F.Cu")
                and p.number == THERMALS[part.ref][0]
                and p.net == "GND"
            ]
            footprint = box(*ep.bounds(ep.size))
            for layer, area in spreaders.items():
                require(
                    area.covers(footprint),
                    f"{part.ref} exposed pad needs continuous {layer} ground",
                )

    vias = via_lands(board)
    check_motor_feed(board, ("C30", "C40"), vias["V12"])
    _check_power_paths(board, planes)

    # MS1 now has a direct L3 connection too. No supply jumper on L4.
    for net, plane in planes.items():
        for at, radius in vias[net]:
            require(
                plane.covers(at.buffer(radius)),
                f"Missing direct {net} plane connection at {at}",
            )

    # Only a plated barrel that reaches the actual rear ground pour can stitch
    # it to L2. Exclude ground pins and all filled thermal holes from this test.
    require(isinstance(rear, Polygon), "Keep the rear ground pour continuous")
    stitches = {
        at: at.buffer(radius)
        for at, radius in vias["GND"]
        if top.covers(at) and rear.covers(at.buffer(radius))
    }
    require(stitches, "No ground stitches between the outer fills and L2")
    breakout = defaultdict(list)
    links = defaultdict(list)

    traces = defaultdict(list)
    routes = defaultdict(list)
    rear_lines = defaultdict(list)
    for layer, net, a, b, width in board.tracks:
        line = LineString([a, b])
        if layer != "F.Cu":
            require(
                layer == "B.Cu" and net in REAR_SIGNALS,
                f"Review return reference for {net} on {layer}",
            )
            rear_lines[net].append(line)
        traces[layer, net].append(line.buffer(width / 2))
        routes[net].append((layer, line, width))

    _check_widths(board, routes)
    # DRC accepts a trace that just clips a test pad. Keep the probe centred
    # on the trace, or directly over solid top ground for the two returns.
    for part in board.footprints:
        if not part.ref.startswith("TP"):
            continue
        (pad,) = part.pads
        centre = Point(pad.xy)
        if pad.net == "GND":
            require(
                any(
                    centre.distance(via) <= MAX_STITCH_MM
                    and top.covers(
                        LineString([centre, via]).buffer(RETURN_WIDTH_MM / 2)
                    )
                    for via in stitches
                ),
                f"{part.ref} needs a short solid top ground path to a via",
            )
        else:
            require(
                any(
                    layer == "F.Cu" and line.covers(centre)
                    for layer, line, _ in routes[pad.net]
                ),
                f"Centre {part.ref} on its {pad.net} trace",
            )

    openings = defaultdict(list)
    for net, points in sorted(vias.items()):
        for at, radius in sorted(points, key=lambda v: (v[0].y, v[0].x)):
            # Allow 20 µm for the polygonal edges of KiCad's 0.20 mm clearance.
            openings[net].append(at.buffer(radius + 0.22))
            if net not in planes:
                opening = via_opening(net, at, radius, R5_PHASE_WIDTH_MM)
                breakout[net].append(("Signal via", net, at, opening))

    for part in board.footprints:
        for pad in part.pads:
            if pad.kind != "thru_hole":
                continue
            opening = pad_opening(pad)
            openings[pad.net].append(opening)
            if part.ref in {"J4", "J5"}:
                breakout[pad.net].append(
                    ("Motor pin", f"{part.ref}.{pad.number}", Point(pad.xy), opening)
                )

    # Subtract only each net's own clearances from the swept track width.
    # Test the entire projection, not just sampled points on the centreline.
    copper = {
        (layer, net): union_all(paths).difference(union_all(openings[net]))
        for (layer, net), paths in traces.items()
    }

    # Check a continuous path all the way between posts, including the
    # breakout at each end. A common polygon alone can hide a long detour.
    require(
        set(breakout) == set(rear_lines) == REAR_SIGNALS,
        "Review missing rear transitions",
    )
    regions = list(get_parts(l3_ground))
    rear_stitches = {}
    for net, lines in sorted(rear_lines.items()):
        endpoints = breakout[net]
        # The UART trunk connects the MCU and both drivers on L4.
        expected = 3 if net == "TMC_BUS" else 2
        require(
            len(endpoints) == expected, f"Expected {expected} L4 terminals for {net}"
        )
        route = union_all(lines)
        require(
            all(route.covers(at) for _, _, at, _ in endpoints),
            f"Missing {net} endpoint on L4",
        )
        # The same connected L3 region must cover the whole route and
        # reach the ground contacts at both ends, including their exits.
        projected = copper["B.Cu", net]
        region = next((area for area in regions if area.covers(projected)), None)
        if region is None or projected.is_empty:
            raise ValueError(
                f"{net} on L4 needs one continuous L3 ground reference. "
                f"Uncovered bounds {projected.difference(l3_ground).bounds}"
            )
        corridor = region.buffer(-RETURN_WIDTH_MM / 2).intersection(
            route.buffer(MAX_STITCH_MM)
        )
        chosen = _return_stitches(
            net, endpoints, stitches, corridor, rear, planes["GND"], region
        )
        rear_stitches[net] = [(post.x, post.y) for post in chosen]
        if net in PHASES:
            driver = "U8.29" if net.startswith("X") else "U9.29"
            holes = [post for post, label in thermal_posts.items() if label == driver]
            require(
                holes and all(region.covers(post) for post in holes),
                f"{net} return is separated from {driver} on L3",
            )

    for ref, center, post in _direct_returns(board, list(stitches)):
        require(
            center.distance(post) <= MAX_STITCH_MM,
            f"{ref} ground connection too far at {center}",
        )
        links[ref].append(post)
    _check_bypass(board, links, planes["GND"])
    for resistor, cap in (
        ("R32", "C27"),
        ("R33", "C31"),
        ("R35", "C34"),
        ("R36", "C37"),
    ):
        # Both parallel shunt connections have direct copper to the local
        # VS bypass return, including a 0.5 mm wide path on each ground fill.
        for start in links[resistor]:
            span = min(
                (LineString([start, end]) for end in links[cap]),
                key=lambda ln: ln.length,
            )
            strip = span.buffer(0.25)
            require(
                planes["GND"].covers(strip) and top.covers(strip),
                f"Ground detour from {resistor} to {cap}",
            )

    front = {net for layer, net in traces if layer == "F.Cu"}
    require(front >= CONTROLS | USB_DATA | CLOCK | PHASES, "Missing expected L1 route")
    check_5vout(
        board,
        union_all(traces["F.Cu", "GND"]),
        top,
        vias["GND"],
        {"U8": "C29", "U9": "C36"},
    )

    pads = {(f.ref, p.number): Point(p.xy) for f in board.footprints for p in f.pads}
    # Check both sides of the clock traces where they pass C14 and GPIO21's R12.
    across = LineString([pads["C14", "2"], pads["R12", "2"]])
    for ref, net in (("C14", "XTAL_P_LOAD"), ("R12", "XTAL_N")):
        crossing = across.intersection(union_all(traces["F.Cu", net]))
        gap = shortest_line(pads[ref, "2"], crossing)
        require(
            gap is not None and any(gap.intersects(land) for land in stitches.values()),
            f"Keep a ground via between {ref}.2 and {net}",
        )

    # Include the clock lands and Y1 body, even where there is no routed line.
    crystal = board.by_ref["Y1"]
    x, y = crystal.xy
    dx, dy = (1.6, 1.25) if crystal.angle % 180 == 0 else (1.25, 1.6)
    clock = union_all(
        [box(x - dx, y - dy, x + dx, y + dy)]
        + [path for net in CLOCK for path in traces["F.Cu", net]]
        + [
            box(*p.bounds(p.size))
            for f in board.footprints
            if f.ref in {"Y1", "C11", "C12", "L3"}
            for p in f.pads
            if p.on_layer("F.Cu")
        ]
    )
    for layer, plane in (("L2", planes["GND"]), ("L3", l3_ground)):
        require(
            any(region.covers(clock) for region in get_parts(plane)),
            f"Keep one continuous {layer} ground under the crystal, loads and clock traces",
        )
    require(
        all(
            route.disjoint(clock) for net in rear_lines for route in traces["B.Cu", net]
        ),
        "Keep rear traces out of the oscillator area",
    )

    # Test the whole routed pair, including bends, in addition to the pitch samples.
    plus, minus = (
        union_all(traces["F.Cu", net] + traces["F.Cu", net + "_CONN"])
        for net in ("USB_DP", "USB_DM")
    )
    usb_gap = plus.distance(minus)
    require(usb_gap >= 0.22 - 1e-6, f"USB trace gap is only {usb_gap:.4f} mm")
    usb = plus.union(minus)
    require(planes["GND"].covers(usb), "Missing L2 ground under USB data")
    # The narrow L1 guard between D+ and the IDLE line needs a stitch at
    # each end. A floating strip or a single-ended tongue is insufficient.
    usb_start, usb_end = pads["U3", "26"], pads["R14", "2"]
    guard = [
        p
        for p in stitches
        if usb_start.x < p.x < usb_end.x and usb_end.y - 1.0 < p.y < usb_end.y
    ]
    require(
        any(
            abs(a.x - b.x) >= 1.5
            and top.covers(LineString([a, b]).buffer(RETURN_WIDTH_MM / 2))
            for a, b in combinations(guard, 2)
        ),
        "Keep the two-ended L1 ground guard between USB D+ and IDLE",
    )
    # Check a local path on L1 so a remote connection through the ground
    # pour cannot mask a missing ESD return at either U4 pad.
    local_ground = union_all([top, *traces["F.Cu", "GND"], *stitches.values()])
    for pin in ("3", "8"):
        pad_center = pads["U4", pin]
        require(
            any(
                region.covers(pad_center)
                and any(
                    pad_center.distance(post) <= 1.0 and region.covers(post)
                    for post in stitches
                )
                for region in get_parts(
                    local_ground.intersection(pad_center.buffer(1.1))
                )
            ),
            f"U4.{pin} needs a local ground via within 1 mm",
        )
    for (layer, net), projection in copper.items():
        if layer == "F.Cu":
            uncovered = projection.difference(planes["GND"])
            require(
                uncovered.is_empty,
                f"{net} on L1 crosses a gap in L2 GND at {uncovered.bounds}",
            )
    return rear_stitches
