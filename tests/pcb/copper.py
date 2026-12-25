"""Reconstruct each order's connectivity without using Gerber net attributes.

Only the dark, metric, straight-line plots produced by these KiCad projects
are supported. Stop on other drawing commands instead of skipping geometry.
"""

import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from shapely import LineString, Point, Polygon, STRtree, box, get_parts, union_all
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry

from pcb.tools.board_data import THERMAL_DRILL_MM, read_drill, require, write_csv
from pcb.tools.kicad_board import Board, children, point_value, values
from tests.pcb.r5_planes import (
    MAX_STITCH_MM,
    PHASES,
    REAR_SIGNALS,
    RETURN_WIDTH_MM,
    USB_DATA,
    Stitches,
)

LAYERS = ("gtl", "g1", "g2", "gbl")


def aperture(kind: str, dimensions: str) -> tuple[Polygon, float | None]:
    args = list(map(float, dimensions.split("X")))
    if kind == "C":
        (diameter,) = args
        return Point(0, 0).buffer(diameter / 2, quad_segs=32), diameter / 2
    if kind == "R":
        x, y = args
        return box(-x / 2, -y / 2, x / 2, y / 2), None
    if kind == "O":
        x, y = args
        r = min(x, y) / 2
        axis = LineString([(r - x / 2, r - y / 2), (x / 2 - r, y / 2 - r)])
        return axis.buffer(r, quad_segs=32), None
    require(
        kind == "RoundRect" and len(args) == 10 and args[-1] == 0,
        f"Unsupported Gerber aperture {kind} {dimensions}",
    )
    corners = list(zip(args[1:9:2], args[2:9:2], strict=True))
    return Polygon(corners).buffer(args[0], quad_segs=32), None


def plot(data: bytes) -> BaseGeometry:
    """Read KiCad's 4.6 mm format, reflecting Y back to board coordinates."""
    lines = data.decode("ascii").splitlines()
    headers = {"%FSLAX46Y46*%", "%MOMM*%", "%LPD*%", "M02*"}
    require(headers.issubset(lines), "Unexpected or incomplete Gerber file")
    tools = {}
    shapes = []
    region: list[tuple[float, float]] | None = None
    previous = selected = None
    macro = False
    for line in lines:
        if line == "%AMRoundRect*":
            macro = True
        elif macro:
            require(
                line.startswith(("0 ", "1,1,", "4,1,", "20,1,")),
                "Unexpected RoundRect definition",
            )
            macro = not line.endswith("*%")
        elif (
            line in headers
            or line == "G01*"
            or line.startswith(("G04", "%TF", "%TA", "%TD", "%TO"))
        ):
            continue
        elif add := re.fullmatch(r"%ADD(\d+)([A-Za-z]+),([0-9X.\-]+)\*%", line):
            tools[add[1]] = aperture(add[2], add[3])
        elif select := re.fullmatch(r"D(\d+)\*", line):
            selected = tools[select[1]]
        elif line == "G36*":
            require(region is None, "Nested Gerber regions")
            region = []
        elif line == "G37*":
            require(
                region and len(region) >= 4 and region[0] == region[-1],
                "Open Gerber contour",
            )
            # KiCad's zone contours can include zero-width cuts to inner rings.
            shapes.append(Polygon(region).buffer(0))
            region = None
        else:
            move = re.fullmatch(r"X(-?\d+)Y(-?\d+)D0([123])\*", line)
            if not move:
                raise ValueError(f"Unsupported Gerber operation {line}")
            xy = int(move[1]) / 1e6, -int(move[2]) / 1e6
            op = move[3]
            if region is not None:
                require(
                    op == ("1" if region else "2"), "Unexpected Gerber region operation"
                )
                region.append(xy)
            elif op == "3":
                if selected is None:
                    raise ValueError("Gerber flash without aperture")
                shapes.append(translate(selected[0], *xy))
            elif op == "1":
                if previous is None or selected is None or not selected[1]:
                    raise ValueError("Unsupported Gerber stroke")
                shapes.append(
                    LineString([previous, xy]).buffer(selected[1], quad_segs=32)
                )
            previous = xy
    require(shapes and not macro and region is None, "Incomplete Gerber geometry")
    return union_all(shapes)


def drill_shapes(path: Path) -> list[Polygon]:
    return [
        (Point(a) if a == b else LineString([a, b])).buffer(d / 2, quad_segs=32)
        for a, b, d in read_drill(path)
    ]


type Node = tuple[str, int]
type Trees = dict[str, STRtree]
type Groups = dict[Node, Node]
type Owners = dict[Node, str]
type Gap = tuple[float, str, str]


def connected_regions(
    plots: dict[str, BaseGeometry], plated: list[Polygon], unplated: list[Polygon]
) -> tuple[Trees, Groups]:
    """Cut the drills, then join only regions that touch a common plated wall."""
    voids = union_all(plated + unplated)
    npth = union_all(unplated)
    trees = {}
    links = defaultdict(set)
    # A 1 µm collar accommodates polygonization at the barrel boundary.
    walls = [hole.buffer(0.001) for hole in plated]
    for layer in LAYERS:
        require(plots[layer].disjoint(npth), f"{layer} touches an unplated hole")
        islands = get_parts(plots[layer].difference(voids))
        tree = trees[layer] = STRtree(islands)
        for i, wall in enumerate(walls):
            hits = tree.query(wall, predicate="intersects")
            if layer in ("gtl", "gbl"):
                require(len(hits) == 1, f"{layer} annulus broken at {wall.centroid}")
            for k in hits:
                links[layer, k].add(("hole", i))
                links["hole", i].add((layer, k))

    groups = {}
    for layer, tree in trees.items():
        for k in range(len(tree)):
            start = (layer, k)
            if start in groups:
                continue
            todo = [start]
            while todo:
                node = todo.pop()
                if node not in groups:
                    groups[node] = start
                    todo.extend(links[node])
    trees["hole"] = STRtree(plated)
    return trees, groups


def closest_copper(
    trees: Trees, groups: Groups, owners: Owners, plots: dict[str, BaseGeometry]
) -> dict[str, Gap]:
    """Measure each net's tightest same-layer gap to a different conductor."""
    nearest: dict[str, Gap] = {}
    for layer in LAYERS:
        tree = trees[layer]
        islands = defaultdict(list)
        for k, shape in enumerate(tree.geometries):
            islands[owners[groups[layer, k]]].append(shape)
        names = list(islands)
        # Group all pieces already joined through other layers. Exclude that
        # entire conductor when searching for the nearest neighbour.
        conductors = STRtree([union_all(shapes) for shapes in islands.values()])
        for name, geometry in zip(names, conductors.geometries, strict=True):
            hits, distances = conductors.query_nearest(
                geometry, exclusive=True, return_distance=True
            )
            if len(hits):
                gap = float(distances[0]), layer, min(names[k] for k in hits)
                if name not in nearest or gap < nearest[name]:
                    nearest[name] = gap
        if layer in ("gtl", "gbl"):
            mask = "gts" if layer == "gtl" else "gbs"
            for opening in get_parts(plots[mask]):
                hits = conductors.query(opening, predicate="intersects")
                require(
                    len(hits) <= 1,
                    f"Mask opening exposes multiple nets at {opening.centroid}",
                )
    return nearest


def check_via_gaps(
    board: Board, pth: Path, trees: Trees, groups: Groups, owners: Owners, report: Path
) -> None:
    """Compare through vias with every other net in the plotted copper."""
    # Excellon rounds centres to 1 µm. Keep the unrounded land centres for
    # the separate ring-edge measurement. Thermal vias are footprint pads.
    drills = read_drill(pth)
    lands = [
        (point_value(v, "at"), values(v, "size")[0], "via")
        for v in children(board.tree, "via")
    ]
    lands.extend(
        (p.xy, p.size[0], f.ref)
        for f in board.footprints
        for p in f.pads
        if p.drill == (THERMAL_DRILL_MM, THERMAL_DRILL_MM)
    )
    vias = []
    for xy, diameter, source in lands:
        (i,) = trees["hole"].query(Point(xy), predicate="intersects")
        a, b, drill = drills[i]
        require(a == b, f"Via at {xy} mapped to a slot")
        vias.append((owners[groups["hole", i]], Point(a), drill, xy, diameter, source))

    copper = {
        layer: [
            (owners[groups[layer, i]], shape)
            for i, shape in enumerate(trees[layer].geometries)
        ]
        for layer in LAYERS
    }

    def nearest(
        point: Point, others: list[tuple[str, BaseGeometry]]
    ) -> tuple[float, str]:
        distances = [(point.distance(shape), name) for name, shape in others]
        gap, _ = min(distances)
        # Include ties at Gerber precision, e.g. the GND via between D- and CC1.
        names = {name for d, name in distances if d <= gap + 1e-6}
        return gap, " ".join(sorted(names))

    rows = []
    for net, centre, drill, xy, diameter, source in vias:
        land = Point(xy)
        hole_gap, hole_net, hole_xy = min(
            (centre.distance(point) - (drill + d) / 2, name, other_xy)
            for name, point, d, other_xy, _, _ in vias
            if name != net
        )
        require(hole_gap >= 0.20 - 1e-6, f"Close via drills at {xy} and {hole_xy}")
        for layer, islands in copper.items():
            others = [(n, shape) for n, shape in islands if n != net]
            distance, neighbour = nearest(centre, others)
            radius, adjacent = (
                (distance, neighbour)
                if xy == (centre.x, centre.y)
                else nearest(land, others)
            )
            gap = distance - drill / 2
            ring_gap = radius - diameter / 2
            # JLC allows 0.20 mm hole-to-copper. Also check thermal drills
            # as component holes on inner layers because of their CAM tag.
            limit = 0.30 if source != "via" and layer in ("g1", "g2") else 0.20
            require(
                gap >= limit - 1e-6 and ring_gap >= 0.10 - 1e-6,
                f"{layer} {net} via at {xy}: drill to {neighbour} {gap:.4f} mm, "
                f"land to {adjacent} {ring_gap:.4f} mm",
            )
            rows.append(
                (
                    layer,
                    source,
                    net,
                    *xy,
                    diameter,
                    centre.x,
                    centre.y,
                    drill,
                    neighbour,
                    round(gap, 6),
                    limit,
                    adjacent,
                    round(ring_gap, 6),
                    hole_net,
                    *hole_xy,
                    round(hole_gap, 6),
                )
            )
    rows.sort(key=lambda row: (row[10], row[13], row[0], row[3:5]))
    write_csv(
        report,
        [
            "Layer",
            "Source",
            "Net",
            "CAD_X_mm",
            "CAD_Y_down_mm",
            "Land_dia_mm",
            "Drill_X_mm",
            "Drill_Y_down_mm",
            "Drill_dia_mm",
            "Drill_neighbour",
            "Drill_to_copper_mm",
            "Drill_limit_mm",
            "Land_neighbour",
            "Land_to_copper_mm",
            "Nearest_other_via_net",
            "Other_CAD_X_mm",
            "Other_CAD_Y_down_mm",
            "Hole_to_hole_mm",
        ],
        rows,
    )


def check_usb_copper(
    board: Board, trees: Trees, groups: Groups, owners: Owners
) -> dict[str, float]:
    """Include the connector and ESD lands, resistor spans and actual drill voids."""
    if board.name == "PCW-MC-01":
        # J1.B7 crosses D+ on the rear using two D− vias without inner lands.
        # Only their drill clearances may interrupt the top pair's L2 reference.
        lanes = [
            union_all(
                [
                    shape
                    for i, shape in enumerate(trees["gtl"].geometries)
                    if owners[groups["gtl", i]] == net
                ]
            )
            for net in ("USB_DP_CONN", "USB_DM_CONN")
        ]
        gap = lanes[0].distance(lanes[1])
        require(gap >= 0.16 - 1e-6, f"USB connector escape gap {gap:.4f} mm")
        barrels = [
            hole
            for i, hole in enumerate(trees["hole"].geometries)
            if owners[groups["hole", i]] == "USB_DM_CONN"
        ]
        require(len(barrels) == 2, "Expected both D− crossover barrels")
        pair = union_all(lanes).difference(union_all(barrels).buffer(0.31))
        require(
            any(
                owners[groups["g1", i]] == "GND" and g.covers(pair)
                for i, g in enumerate(trees["g1"].geometries)
            ),
            "Interrupted L2 return under the USB channel",
        )
        return {"USB_min_copper_gap_mm": round(gap, 4)}
    data = {}
    for i, region in enumerate(trees["gtl"].geometries):
        net = owners[groups["gtl", i]]
        if net in USB_DATA:
            require(net not in data, f"Split L1 USB conductor on {net}")
            data[net] = region
    require(data.keys() == USB_DATA, "Missing USB copper in the order ZIP")
    parts = {f.ref: f for f in board.footprints}
    lanes = []
    for name, ref in (("USB_DP", "R14"), ("USB_DM", "R15")):
        bridge = LineString([p.xy for p in parts[ref].pads]).buffer(0.14)
        lane = union_all([data[name], bridge, data[name + "_CONN"]])
        require(isinstance(lane, Polygon), f"Review {ref} series connection")
        lanes.append(lane)
    gap = lanes[0].distance(lanes[1])
    require(gap >= 0.20 - 1e-6, f"USB land or escape gap is {gap:.4f} mm")

    # Include the space between the coupled traces when testing the reference.
    # The 0.20 mm guard on the drilled plane is a board-specific margin.
    pair = union_all(lanes)
    projection = pair.buffer(0.20)
    ground = next(
        (
            region
            for i, region in enumerate(trees["g1"].geometries)
            if owners[groups["g1", i]] == "GND" and region.covers(projection)
        ),
        None,
    )
    if ground is None:
        raise ValueError("Interrupted L2 return under the USB channel")
    return {
        "USB_min_copper_gap_mm": round(gap, 4),
        "USB_drilled_L2_margin_mm": round(pair.distance(ground.boundary), 4),
    }


def check_l3_returns(
    board: Board,
    trees: Trees,
    groups: Groups,
    owners: Owners,
    stitches: Stitches | None,
    report: Path,
) -> None:
    """Test the selected return paths again on the drilled manufacturing plots."""
    copper = defaultdict(list)
    for layer in ("g2", "gbl"):
        for i, shape in enumerate(trees[layer].geometries):
            copper[layer, owners[groups[layer, i]]].append(shape)

    def ground_hole(xy: tuple[float, float]) -> BaseGeometry:
        (i,) = trees["hole"].query(Point(xy), predicate="intersects")
        require(owners[groups["hole", i]] == "GND", f"Missing GND barrel at {xy}")
        hole: BaseGeometry = trees["hole"].geometries[i]
        return hole

    drivers = ("U9", "U10") if board.name == "PCW-MC-01" else ("U8", "U9")
    thermal = {
        part.ref: [ground_hole(p.xy) for p in part.pads if p.kind == "thru_hole"]
        for part in board.footprints
        if part.ref in drivers
    }
    lines = defaultdict(list)
    for segment in children(board.tree, "segment"):
        if values(segment, "layer") == ["B.Cu"]:
            (net,) = values(segment, "net")
            ends = [point_value(segment, key) for key in ("start", "end")]
            lines[net].append(LineString(ends))
    holes_by_net = defaultdict(list)
    for i, hole in enumerate(trees["hole"].geometries):
        holes_by_net[owners[groups["hole", i]]].append(hole)
    if stitches is not None:
        require(
            lines.keys() == stitches.keys() == REAR_SIGNALS, "Review CAM return nets"
        )
    rails = union_all(copper["g2", "V12"] + copper["g2", "V3V3"])
    rows = []
    half = RETURN_WIDTH_MM / 2
    for net in sorted(lines):
        rear = union_all(copper["gbl", net])
        gap = rear.distance(rails)
        require(gap > 0, f"{net} on L4 crosses L3 supply copper")
        # Only the terminal lands and their 0.20 mm clearance may interrupt
        # the projection. Allow 10 µm for KiCad's polygonal clearance arcs.
        lands = copper["g2", net]
        # A via with unused inner lands removed clears the drill by 0.30 mm.
        terminals = holes_by_net[net]
        expected = len(stitches[net]) if stitches is not None else 2
        require(
            len(terminals) == expected, f"Expected {expected} L4 terminals for {net}"
        )
        clearance = union_all(lands).buffer(0.21, quad_segs=32)
        for terminal in terminals:
            if not any(land.distance(terminal) <= 0.001 for land in lands):
                clearance = clearance.union(terminal.buffer(0.31, quad_segs=32))
        projected = rear.difference(clearance)
        region = next((g for g in copper["g2", "GND"] if g.covers(projected)), None)
        if region is None or projected.is_empty:
            raise ValueError(f"{net} lost full-width L3 ground on the drilled plots")
        # The via centres are now holes. A disc fitting inside the copper must
        # reach each plated wall from one connected corridor. Use the same
        # 1 µm wall tolerance as connected_regions.
        # Use preselected posts when the board specifies them. Otherwise
        # find a local plated return to L2 for each end on this L3 island.
        if stitches is None:
            contacts = [
                hole for hole in holes_by_net["GND"] if region.distance(hole) <= 0.001
            ]
            points = []
            for terminal in terminals:
                nearest = min(
                    (hole.centroid for hole in contacts), key=terminal.centroid.distance
                )
                require(
                    terminal.centroid.distance(nearest) <= MAX_STITCH_MM + 0.001,
                    f"Missing local ground return for {net} at {terminal.centroid}",
                )
                points.append((nearest.x, nearest.y))
        else:
            points = stitches[net]
        holes = [ground_hole(xy) for xy in points]
        route = union_all(lines[net])
        corridor = region.buffer(-half, quad_segs=32).intersection(
            route.buffer(MAX_STITCH_MM)
        )
        require(
            len(holes) == len(terminals)
            and all(region.distance(h) <= 0.001 for h in holes)
            and any(
                all(path.distance(h) <= half + 0.001 for h in holes)
                for path in get_parts(corridor)
                if path.geom_type == "Polygon"
            ),
            f"{net} lost its {RETURN_WIDTH_MM} mm L3 path between GND barrels",
        )
        driver = ""
        if net in PHASES:
            driver = drivers[0] if net.startswith("X") else drivers[1]
            require(
                len(thermal[driver]) == 16
                and all(region.distance(h) <= 0.001 for h in thermal[driver]),
                f"{net} lost L3 contact with {driver} thermal vias",
            )
        rows.append(
            (
                net,
                round(route.length, 4),
                round(projected.area, 5),
                round(gap, 4),
                *points[0],
                *points[1],
                *(points[2] if len(points) == 3 else ("", "")),
                RETURN_WIDTH_MM,
                driver,
            )
        )
    write_csv(
        report,
        (
            "Net",
            "L4_length_mm",
            "L4_over_L3_GND_mm2",
            "L3_supply_gap_mm",
            "GND1_X_mm",
            "GND1_Y_mm",
            "GND2_X_mm",
            "GND2_Y_mm",
            "GND3_X_mm",
            "GND3_Y_mm",
            "Verified_path_width_mm",
            "Driver_thermal_GND",
        ),
        rows,
    )


def read_plots(cam: Path) -> dict[str, BaseGeometry]:
    """Read the extracted copper, mask and paste layers once for both checks."""
    plots = {}
    for suffix in (*LAYERS, "gts", "gbs", "gtp"):
        (path,) = cam.glob(f"*.{suffix}")
        plots[suffix] = plot(path.read_bytes())
    return plots


def check_connectivity(
    board: Board,
    netlist: Path,
    cam: Path,
    plots: dict[str, BaseGeometry],
    report: Path,
    stitches: Stitches | None,
) -> dict[str, float]:
    """Compare the actual manufacturing files to the exported schematic pins."""
    (pth,) = cam.glob("*-PTH.drl")
    (npth,) = cam.glob("*-NPTH.drl")
    for layer in ("gtl", "gts"):
        require(
            plots["gtp"].difference(plots[layer]).area < 1e-6,
            f"Stencil extends beyond {layer} openings or lands",
        )
    trees, groups = connected_regions(plots, drill_shapes(pth), drill_shapes(npth))

    def locate(xy: tuple[float, float], side: str, drilled: bool) -> Node:
        point = Point(xy)
        hits = trees["hole"].query(point, predicate="intersects")
        if drilled or len(hits):
            # The solid exposed pads overlap filled barrels on both faces.
            require(len(hits) == 1, f"Missing or ambiguous barrel at {xy}")
            return groups["hole", hits[0]]
        hits = trees[side].query(point, predicate="intersects")
        require(len(hits) == 1, f"Missing or ambiguous {side} land at {xy}")
        return groups[side, hits[0]]

    expected = {}
    for element in ET.parse(netlist).findall("./nets/net"):
        for node in element.findall("node"):
            pin = node.attrib["ref"], node.attrib["pin"]
            require(pin not in expected, f"Duplicate schematic pin {pin}")
            expected[pin] = element.attrib["name"]

    found = set()
    terminals = defaultdict(list)
    owners: Owners = {}
    circuit: dict[str, Node] = {}
    for part in board.footprints:
        for pad in part.pads:
            if not pad.number:
                continue
            pin = part.ref, pad.number
            if part.ref.startswith("TP"):
                net = pad.net
                require(net in expected.values(), f"Unknown test net at {part.ref}")
            elif part.ref.startswith("H"):
                require(not pad.net, f"Mounting hole {part.ref} connected")
                net = "isolated-" + part.ref
            else:
                net = expected[pin]
                found.add(pin)
                require(
                    pad.net.replace("{slash}", "/") == net,
                    f"PCB differs from schematic at {pin}",
                )
                # J3's four mechanical tabs share the same NC pin number.
                if pin == ("J3", "3") and net.startswith("unconnected-"):
                    net += str(pad.xy)
            side = "gtl" if pad.on_layer("F.Cu") else "gbl"
            group = locate(pad.xy, side, pad.kind == "thru_hole")
            for mask, suffix in (("F.Mask", "gts"), ("B.Mask", "gbs")):
                if pad.on_layer(mask):
                    require(
                        plots[suffix].covers(Point(pad.xy)),
                        f"Missing {mask} opening at {pin}",
                    )
            require(
                owners.setdefault(group, net) == net,
                f"CAM short at {pin}: {net} to {owners[group]}",
            )
            require(
                circuit.setdefault(net, group) == group,
                f"CAM open on {net} at {pin} {pad.xy}",
            )
            terminals[net].append(".".join(pin))
    require(
        found == expected.keys(), f"Missing schematic pins {expected.keys() - found}"
    )
    for via in children(board.tree, "via"):
        xy = point_value(via, "at")
        net = values(via, "net")[0]
        require(
            locate(xy, "gtl", True) == circuit[net], f"Disconnected {net} via at {xy}"
        )
    orphaned = set(groups.values()) - owners.keys()
    require(not orphaned, f"Isolated copper without a terminal: {orphaned}")
    check_l3_returns(
        board, trees, groups, owners, stitches, report.with_name("cam-returns.csv")
    )
    check_via_gaps(board, pth, trees, groups, owners, report.with_name("via-gaps.csv"))

    nets = sorted({n for n in expected.values() if not n.startswith("unconnected-")})
    nearest = closest_copper(trees, groups, owners, plots)
    rows = []
    for net in nets:
        gap, layer, other = nearest[net]
        pins = " ".join(sorted(set(terminals[net])))
        rows.append((net, len(terminals[net]), pins, round(gap, 4), layer, other))
    write_csv(
        report,
        [
            "Net",
            "Numbered_pads",
            "Connected_pins",
            "Closest_gap_mm",
            "Layer",
            "Neighbour",
        ],
        rows,
    )
    return {
        "working_nets": len(nets),
        "schematic_pins": len(found),
        "numbered_pads": sum(map(len, terminals.values())),
        "routed_vias": len(board.vias),
        **check_usb_copper(board, trees, groups, owners),
    }
