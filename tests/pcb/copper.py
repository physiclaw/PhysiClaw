"""Reconstruct each order's connectivity without using Gerber net attributes.

Only the dark, metric, straight-line plots produced by these KiCad projects
are supported. Stop on other drawing commands instead of skipping geometry.
"""

import re
from collections import defaultdict
from collections.abc import Callable
from functools import cache
from itertools import batched
from math import cos, pi, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import shapely
from shapely import LineString, Point, Polygon, STRtree, box, get_parts, union_all
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry

from pcb.tools.board_data import THERMAL_DRILL_MM, read_drill, require, write_csv
from pcb.tools.kicad_board import Board, children, point_value, values
from tests.pcb.r5_planes import (
    MAX_SIGNAL_STITCH_MM,
    MAX_STITCH_MM,
    PAIRED_RETURNS,
    PHASES,
    R5_PHASE_WIDTH_MM,
    REAR_SIGNALS,
    RETURN_WIDTH_MM,
    USB_DATA,
    Stitches,
    pad_opening,
    via_opening,
)

LAYERS = ("gtl", "g1", "g2", "gbl")
LOCAL_RETURN_BOARDS = {"PCW-MC-C3", "PCW-MC-S3", "PCW-MC-R5"}


def aperture(kind: str, dimensions: str) -> tuple[Polygon, float | None]:
    args = list(map(float, dimensions.split("X")))
    if kind == "C":
        (diameter,) = args
        return Point(0, 0).buffer(diameter / 2, quad_segs=32), diameter / 2
    if kind == "R":
        x, y = args
        return box(-x / 2, -y / 2, x / 2, y / 2), None
    if kind == "Outline5P":
        # The MINI-1 exposed ground land has a clipped upper left corner.
        require(len(args) == 11 and args[-1] == 0, "Unexpected pentagon orientation")
        return Polygon([(x, -y) for x, y in batched(args[:-1], 2)]), None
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
    # KiCad declares all four outline macros even if only one is used.
    outlines = {f"%AMOutline{n}P*": n for n in range(5, 9)}
    headers = {"%FSLAX46Y46*%", "%MOMM*%", "%LPD*%", "M02*"}
    require(headers.issubset(lines), "Unexpected or incomplete Gerber file")
    tools = {}
    shapes = []
    region: list[tuple[float, float]] | None = None
    previous = selected = None
    macro = False
    commands = iter(lines)
    for line in commands:
        if line == "%AMRoundRect*":
            macro = True
        elif macro:
            require(
                line.startswith(("0 ", "1,1,", "4,1,", "20,1,")),
                "Unexpected RoundRect definition",
            )
            macro = not line.endswith("*%")
        elif line in outlines:
            n = outlines.pop(line)
            body = next((s for s in commands if not s.startswith("0 ")), None)
            coords = ",".join(f"${k}" for k in range(1, 2 * n + 1))
            require(
                body == f"4,1,{n},{coords},$1,$2,${2 * n + 1}*%",
                "Unexpected outline definition",
            )
        elif (
            line in headers
            or line == "G01*"
            or line.startswith(("G04", "%TF", "%TA", "%TD", "%TO"))
        ):
            continue
        elif add := re.fullmatch(
            r"%ADD(\d+)([A-Za-z]+|Outline5P),([0-9X.\-]+)\*%", line
        ):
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


def legend_ink(path: Path) -> BaseGeometry:
    """Measure the full positive ink before KiCad subtracts the mask openings."""
    artwork, clear = path.read_bytes().replace(b"\r\n", b"\n").split(b"%LPC*%")
    # No later positive artwork may be ignored.
    require(clear.split(b"%LPD*%")[1:] == [b"\nM02*\n"], "Unexpected legend polarity")

    def semicircle(m: re.Match[bytes]) -> bytes:
        # Six clockwise semicircles outline the three electrolytics. Approximate
        # each by chords with less than 0.1 µm sagitta at the 4.12 mm radius.
        x, y, end_x, end_y, i = map(int, m.groups())
        require(
            end_x == x + 2 * i and end_y == y and 0 < abs(i) <= 4_120_000,
            "Unexpected silkscreen arc",
        )
        points = [f"X{x}Y{y}D02*"]
        for k in range(1, 257):
            angle = pi * k / 256
            u = round(x + i - i * cos(angle))
            v = round(y + i * sin(angle))
            points.append(f"X{u}Y{v}D01*")
        return "\n".join(points).encode("ascii")

    lines = re.sub(
        rb"X(-?\d+)Y(-?\d+)D02\*\nG75\*\nG02\*\nX(-?\d+)Y(-?\d+)I(-?\d+)J0D01\*",
        semicircle,
        artwork,
    )
    return plot(lines + b"M02*\n")


def check_s3_process(cam: Path, plots: dict[str, BaseGeometry]) -> None:
    """Check continuity across the S3 power pads and common surface rules."""
    # D4 pin 1 has two parallel 12 V feeds to L3 vias. Keep the copper
    # continuous between them so a 0.09 mm same-net etch slot cannot recur.
    require(
        plots["gtl"].covers(box(112.53, 71.13, 114.55, 72.07)),
        "Keep the copper between D4's two V12 vias solid",
    )
    # Q2 source pads and their two columns of vias share a single copper area.
    require(
        plots["gtl"].covers(box(115.50, 76.02, 118.50, 78.56)),
        "Keep the copper across Q2 pins 1–3 and their six vias solid",
    )
    check_surface_process(cam, plots)


def check_surface_process(cam: Path, plots: dict[str, BaseGeometry]) -> None:
    """Guard the green-mask, white-legend and 0.10 mm stencil order."""
    for suffix, mask in (("gto", "gts"), ("gbo", "gbs")):
        (path,) = cam.glob(f"*.{suffix}")
        ink = legend_ink(path)
        distance = ink.distance(plots[mask])
        require(distance >= 0.15 - 1e-6, f"{suffix} to {mask} is {distance:.4f} mm")
        openings = get_parts(plots[mask])
        tree = STRtree(openings)
        _, gaps = tree.query_nearest(openings, exclusive=True, return_distance=True)
        require(min(gaps) >= 0.10 - 1e-6, f"Thin {mask} solder mask web")
    for aperture in get_parts(plots["gtp"]):
        ratio = aperture.area / (0.10 * aperture.length)
        require(
            ratio > 0.66, f"Stencil release ratio {ratio:.3f} at {aperture.centroid}"
        )
    (npth,) = cam.glob("*-NPTH.drl")
    holes = union_all(drill_shapes(npth))
    for layer in LAYERS:
        require(holes.distance(plots[layer]) >= 0.20 - 1e-6, f"{layer} near NPTH")


def drill_shapes(path: Path) -> list[Polygon]:
    return [
        (Point(a) if a == b else LineString([a, b])).buffer(d / 2, quad_segs=32)
        for a, b, d in read_drill(path)
    ]


type Node = tuple[str, int]
type Trees = dict[str, STRtree]
type Groups = dict[Node, Node]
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


class CopperLayer:
    """Keep net names in spatial index order and group disconnected pieces by net."""

    def __init__(self, tree: STRtree, nets: list[str]) -> None:
        self.tree = tree
        self.nets = np.asarray(nets, dtype=object)
        self.by_net: dict[str, list[BaseGeometry]] = defaultdict(list)
        for net, shape in zip(nets, tree.geometries, strict=True):
            self.by_net[net].append(shape)

    def nearest_other(self, feature: BaseGeometry, net: str) -> tuple[float, str]:
        other = self.nets != net
        distances = shapely.distance(feature, self.tree.geometries[other])
        gap = float(distances.min())
        # Include ties at Gerber precision.
        names = self.nets[other][distances <= gap + 1e-6]
        return gap, " ".join(sorted(set(names)))


type Copper = dict[str, CopperLayer]


def closest_copper(copper: Copper, plots: dict[str, BaseGeometry]) -> dict[str, Gap]:
    """Measure each net's tightest same-layer gap to a different conductor."""
    nearest: dict[str, Gap] = {}
    for layer in LAYERS:
        islands = copper[layer].by_net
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


def check_l3_supplies(copper: Copper) -> None:
    """Require one drilled plane per rail, directly connected at every barrel."""
    # A bridge on another layer can hide a divided plane in the netlist.
    l3 = copper["g2"].by_net
    for rail in ("V3V3", "V12"):
        require(len(l3[rail]) == 1, f"Split {rail} plane on drilled L3")
        plane = l3[rail][0].buffer(0.001)
        for drill in copper["hole"].by_net[rail]:
            require(
                plane.covers(drill.boundary),
                f"Missing direct L3 {rail} connection at {drill.centroid}",
            )


def check_c3_power(copper: Copper) -> None:
    """Check feedback clearance and supply paths after drilling."""
    # Include the feedback lands, which extend beyond the traces.
    front = copper["gtl"].by_net
    feedback = union_all(front["Net-(U1-FB)"])
    for net, minimum in (
        ("X_STEP", 2.81),
        ("X_DIR", 2.29),
        ("BUCK_BST", 1.20),
        ("BUCK_SW", 1.65),
    ):
        gap = feedback.distance(union_all(front[net]))
        require(gap >= minimum - 1e-6, f"U1 feedback to {net} is {gap:.4f} mm")

    # A 1 mm inset leaves the paths available to a 2 mm diameter disc.
    logic = copper["g2"].by_net["V3V3"][0]
    feed = logic.intersection(box(116, 61, 127, 69.8))
    waypoints = shapely.multipoints(
        [(117.2, 64.25), (118.5, 67.2), (121.61, 68.6), (125, 66.8)]
    )
    require(
        any(path.covers(waypoints) for path in get_parts(feed.buffer(-1))),
        "U5 lost the 2 mm L3 feed from the buck past the SOL_CMD return",
    )
    drivers = logic.intersection(box(116, 72, 137, 80.8))
    require(
        any(
            path.bounds[0] <= 120.8 and path.bounds[2] >= 133.3
            for path in get_parts(drivers.buffer(-1))
        ),
        "Keep a 2 mm path across the L3 driver logic supply",
    )


def check_c3_track_gaps(board: Board, copper: Copper, report: Path) -> None:
    """Measure round-ended tracks against the drilled copper on their own layer."""
    rows = []
    for track in board.tracks:
        layer = {"F.Cu": "gtl", "B.Cu": "gbl"}[track.layer]
        path = LineString(track.ends)
        distance, neighbour = copper[layer].nearest_other(path, track.net)
        # Subtract the exact radius, including at 45 degree turns and end caps.
        gap = distance - track.width / 2
        # Layout regression margin above the 0.15 mm fabrication minimum.
        require(
            gap >= 0.16 - 1e-6,
            f"{track} to {neighbour} on {layer} measures {gap:.6f} mm",
        )
        rows.append(
            (
                layer,
                track.net,
                *track.start,
                *track.end,
                track.width,
                neighbour,
                round(gap, 6),
            )
        )
    rows.sort(key=lambda row: row[-1])
    write_csv(
        report,
        [
            "Layer",
            "Net",
            "Start_X_mm",
            "Start_Y_down_mm",
            "End_X_mm",
            "End_Y_down_mm",
            "Width_mm",
            "Neighbour",
            "Copper_gap_mm",
        ],
        rows,
    )


def check_via_gaps(
    board: Board,
    pth: Path,
    copper: Copper,
    plots: dict[str, BaseGeometry],
    report: Path,
) -> None:
    """Compare through vias with every other net in the plotted copper."""
    # Common fabrication limits. The C3 has extra clearance at the via lands.
    land_limit, hole_limit = 0.15, 0.25
    required_gap = 0.165 if board.name == "PCW-MC-C3" else land_limit
    # Excellon rounds centres to 1 µm. Keep the unrounded land centres for
    # the separate ring-edge measurement. Thermal vias are footprint pads.
    drills = read_drill(pth)
    lands = [
        (point_value(v, "at"), values(v, "size")[0], "via", values(v, "net")[0])
        for v in children(board.tree, "via")
    ]
    lands.extend(
        (p.xy, p.size[0], f.ref, p.net)
        for f in board.footprints
        for p in f.pads
        if p.drill == (THERMAL_DRILL_MM, THERMAL_DRILL_MM)
    )
    vias = []
    via_hits = set()
    for xy, diameter, source, net in lands:
        (i,) = copper["hole"].tree.query(Point(xy), predicate="intersects")
        a, b, drill = drills[i]
        require(a == b, f"Via at {xy} mapped to a slot")
        require(
            i not in via_hits and copper["hole"].nets[i] == net,
            f"Wrong via drill or net at {xy}",
        )
        via_hits.add(i)
        vias.append((net, Point(a), drill, xy, diameter, source))

    # Include the complete drill path of plated slots, not only the two ends.
    component_holes = [
        (copper["hole"].nets[i], Point(a) if a == b else LineString([a, b]), d)
        for i, (a, b, d) in enumerate(drills)
        if i not in via_hits
    ]

    rows = []
    for net, centre, drill, xy, diameter, source in vias:
        land = Point(xy)
        hole_gap, hole_net, hole_xy = min(
            (centre.distance(point) - (drill + d) / 2, name, other_xy)
            for name, point, d, other_xy, _, _ in vias
            if name != net
        )
        require(
            hole_gap >= hole_limit - 1e-6, f"Close via drills at {xy} and {hole_xy}"
        )
        pad_gap, pad_net = min(
            (centre.distance(path) - (drill + d) / 2, name)
            for name, path, d in component_holes
            if name != net
        )
        require(
            pad_gap >= hole_limit - 1e-6,
            f"Via {xy} too close to a {pad_net} component drill",
        )
        for layer in LAYERS:
            distance, neighbour = copper[layer].nearest_other(centre, net)
            radius, adjacent = (
                (distance, neighbour)
                if xy == (centre.x, centre.y)
                else copper[layer].nearest_other(land, net)
            )
            gap = distance - drill / 2
            ring_gap = radius - diameter / 2
            # Some inner lands have been removed. The drill rule still applies
            # there, but there is no copper ring from which to measure a gap.
            has_land = plots[layer].covers(land)
            inner = layer in ("g1", "g2")
            require(inner or has_land, f"Missing {layer} via land at {xy}")
            limit = 0.30 if inner else 0.25
            require(
                gap >= limit - 1e-6
                and (not has_land or ring_gap >= required_gap - 1e-6),
                f"{layer} {net} via at {xy}: drill to {neighbour} {gap:.4f} mm, "
                f"land to {adjacent} {ring_gap:.6f} mm",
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
                    adjacent if has_land else "",
                    round(ring_gap, 6) if has_land else None,
                    hole_net,
                    *hole_xy,
                    round(hole_gap, 6),
                    pad_net,
                    round(pad_gap, 6),
                    land_limit if has_land else None,
                    hole_limit,
                )
            )
    rows.sort(key=lambda row: (row[10], row[0], row[3:5]))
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
            "Nearest_component_hole_net",
            "Hole_to_component_hole_mm",
            "Land_limit_mm",
            "Hole_to_hole_limit_mm",
        ],
        rows,
    )


def usb_sections(
    board: Board,
    copper: Copper,
    plots: dict[str, BaseGeometry],
) -> dict[str, float]:
    """Measure perpendicular cuts in the actual order, away from pads and bends."""
    from tests.pcb.usb_impedance import check_stackup, impedance

    check_stackup(board, "F")
    if board.name == "PCW-MC-01":
        check_stackup(board, "B")

    top = {n: union_all(copper["gtl"].by_net[n]) for n in USB_DATA | {"GND"}}
    l2 = union_all(copper["g1"].by_net["GND"])
    result = {}

    def check(
        x: float,
        y: float,
        dx: int,
        dy: int,
        suffix: str = "_CONN",
        *,
        separated: bool = False,
        crossover: bool = False,
    ) -> None:
        # (dx, dy) points to D+ in component-side coordinates.
        origin = Point(x, y)
        if crossover:
            layer = {
                n: union_all(copper["gbl"].by_net[n]) for n in ("GND", "USB_DM_CONN")
            }
            plane, mask = union_all(copper["g2"].by_net["GND"]), plots["gbs"]
            key, width, pitch, target = "USB_L4_DM", 0.364, 0.0, 45
        else:
            layer = top
            plane, mask = l2, plots["gts"]
            key, width, pitch, target = (
                ("USB_separated", 0.36, 1.70, 90)
                if separated
                else ("USB_coupled", 0.28, 0.50, 90)
            )
        half_span = (pitch + width) / 2 + 0.30
        scale = half_span / sqrt(dx * dx + dy * dy)
        for sign in (-1, 1):
            net = ("USB_DM" if sign < 0 or crossover else "USB_DP") + suffix
            location = f"{board.name} {net} at ({x}, {y})"
            ray = LineString([(x, y), (x + sign * dx * scale, y + sign * dy * scale)])
            trace = ray.intersection(layer[net])
            guard = ray.intersection(layer["GND"])
            require(
                isinstance(trace, LineString) and not trace.is_empty,
                f"Missing trace on {location}",
            )
            require(
                plane.covers(ray) and mask.disjoint(ray),
                f"USB reference plane or mask opening on {location}",
            )

            measured_width = trace.length * (2 if crossover else 1)
            measured_pitch = (
                0.0 if crossover else 2 * trace.distance(origin) + trace.length
            )
            # The end of the ray must hit the *outside* GND pour. For the
            # separated lanes check the complete center strip independently.
            guards = sorted(get_parts(guard), key=origin.distance)
            require(
                len(guards) == (2 if separated else 1)
                and guards[-1].covers(Point(ray.coords[-1])),
                f"Check the coplanar ground on {location}",
            )
            outer = guards[-1]
            gap = trace.distance(outer)
            require(
                abs(measured_width - width) < 0.001
                and abs(measured_pitch - pitch) < 0.001
                and abs(gap - 0.2005) < 0.001,
                f"Recalculate {location}: width {measured_width:.4f}, pitch {measured_pitch:.4f}, GND gap {gap:.4f} mm",
            )
            if separated:
                inner = guards[0]
                require(
                    inner.covers(origin) and abs(trace.distance(inner) - gap) < 0.001,
                    f"Check the center GND strip on {location}",
                )

            # Ignore Gerber polygon rounding below 0.1 micrometre.
            ohms = impedance(
                round(measured_width, 4),
                round(measured_pitch, 4),
                round(gap, 4),
                center_ground=separated,
            )
            require(
                abs(ohms - target) <= target * 0.10,
                f"{location} estimated {ohms:.2f} ohms",
            )
            result[key + "_ohm"] = round(ohms, 2)

    if board.name == "PCW-MC-01":
        # The GND land near X=156.8 has an opening in the solder mask.
        for x in (157.5, 158.0, 160.6, 161.3):
            check(x, 63.0, 0, 1)
        check(162.065, 63.15, 1, 0, crossover=True)
    elif board.name in {"PCW-MC-C3", "PCW-MC-R5"}:
        check(140.65, 63.0, 0, -1)
        check(137.61, 61.2, 1, 0)
        check(136.8, 59.4985535, 1, -1)
        if board.name == "PCW-MC-R5":
            check(131.98, 57.79, 0, -1, "")
    else:
        check(109.2, 63.0, 0, 1)
        for x in (112.8, 114.0, 115.2):
            check(x, x - 48.8635535, -1, 1)
        check(117.2, 67.565, 0, 1, separated=True)
        check(120.5, 67.565, 0, 1, "", separated=True)
    return result


def check_usb_copper(board: Board, copper: Copper) -> dict[str, float]:
    """Include the connector and ESD lands, resistor spans and actual drill voids."""
    top = copper["gtl"].by_net
    planes = copper["g1"].by_net["GND"]
    if board.name == "PCW-MC-01":
        # Only the two D− crossover barrels may interrupt the top pair's L2 reference.
        lanes = [union_all(top[n]) for n in ("USB_DP_CONN", "USB_DM_CONN")]
        gap = lanes[0].distance(lanes[1])
        require(gap >= 0.16 - 1e-6, f"USB connector escape gap {gap:.4f} mm")
        barrels = copper["hole"].by_net["USB_DM_CONN"]
        require(len(barrels) == 2, "Expected both D− crossover barrels")
        pair = union_all(lanes).difference(union_all(barrels).buffer(0.31))
        require(
            any(g.covers(pair) for g in planes),
            "Interrupted L2 return under the USB channel",
        )
        return {"USB_min_copper_gap_mm": round(gap, 4)}
    for net in USB_DATA:
        require(len(top[net]) == 1, f"Missing or split L1 USB conductor on {net}")
    lanes = []
    for name in ("USB_DP", "USB_DM"):
        ref = board.ref_on("R", name)
        bridge = LineString([p.xy for p in board.by_ref[ref].pads]).buffer(0.14)
        lane = union_all([top[name][0], bridge, top[name + "_CONN"][0]])
        require(isinstance(lane, Polygon), f"Review {ref} series connection")
        lanes.append(lane)
    gap = lanes[0].distance(lanes[1])
    require(gap >= 0.20 - 1e-6, f"USB land or escape gap is {gap:.4f} mm")

    # Include the space between the coupled traces when testing the reference.
    # The 0.20 mm guard on the drilled plane is a board-specific margin.
    pair = union_all(lanes)
    projection = pair.buffer(0.20)
    ground = next((region for region in planes if region.covers(projection)), None)
    if ground is None:
        raise ValueError("Interrupted L2 return under the USB channel")
    return {
        "USB_min_copper_gap_mm": round(gap, 4),
        "USB_drilled_L2_margin_mm": round(pair.distance(ground.boundary), 4),
    }


def check_top_returns(board: Board, copper: Copper) -> None:
    """Project front copper, including pads and branches, onto the drilled L2 plane."""
    planes = copper["g1"].by_net["GND"]
    if len(planes) != 1 or not isinstance(planes[0], Polygon):
        raise ValueError(f"{board.name} needs a single connected L2 ground plane")
    plane = planes[0]
    boundary = Polygon(plane.exterior)
    openings = STRtree([Polygon(ring) for ring in plane.interiors])
    top = copper["gtl"]
    for net in ("X_DIR", "X_STEP", "Y_DIR", "Y_STEP"):
        runs = top.by_net[net]
        if board.name == "PCW-MC-R5" and net in {"X_DIR", "X_STEP"}:
            # One L4 crossing separates the two L1 runs at their own antipads.
            require(len(runs) == 2, f"Check both L1 runs of {net}")
        else:
            require(
                len(runs) == 1 and plane.covers(runs[0]), f"Broken {net} lane or return"
            )
    for net, trace in zip(top.nets, top.tree.geometries, strict=True):
        if net == "GND" or net.startswith(("isolated-", "unconnected-")):
            continue
        require(boundary.covers(trace), f"{net} extends beyond L2 ground")
        # A trace may enter its own drill clearance, but two different
        # nets sharing a clearance would cut the ground between them.
        for j in openings.query(trace, predicate="intersects"):
            opening = openings.geometries[j]
            drills = {
                copper["hole"].nets[k]
                for k in copper["hole"].tree.query(opening, predicate="intersects")
            }
            require(
                drills == {net},
                f"{net} crosses L2 opening for {drills} at {opening.centroid}",
            )


def check_ground_pads(
    board: Board,
    copper: Copper,
    posts: dict[Point, tuple[BaseGeometry, float]],
) -> None:
    """Check the path to the plated wall so a nearby via across a slot cannot pass."""
    half = RETURN_WIDTH_MM / 2
    paired = (
        PAIRED_RETURNS
        if board.name in {"PCW-MC-C3", "PCW-MC-R5"}
        else {"R33", "R34", "R36", "R37", "C6", "U4"}
    )
    for part in board.footprints:
        if (
            part.ref not in paired
            and part.ref != "SW1"
            and not part.ref.startswith("TP")
        ):
            continue
        for pad in part.pads:
            if pad.net != "GND":
                continue
            limit = 1.1 if part.ref.startswith("TP") else 1.5
            count = 0
            at = Point(pad.xy)
            for post, (hole, _) in posts.items():
                if at.distance(post) > limit:
                    continue
                strip = LineString([at, post]).buffer(half, cap_style="flat")
                access = strip.difference(hole.buffer(0.001))
                if any(
                    area.covers(access) for area in copper["gtl"].by_net["GND"]
                ) and any(
                    area.distance(hole) <= 0.001 for area in copper["g1"].by_net["GND"]
                ):
                    count += 1
            require(
                count >= (2 if part.ref in paired else 1),
                f"{part.ref} at {at} needs a direct return to L2",
            )

    if board.name == "PCW-MC-R5":
        # C34's via is above the UART. Keep a short path to the shunt
        # across the front pour without requiring a trip through that via.
        pads = [
            pad.xy
            for ref in ("C34", "R35")
            for pad in board.by_ref[ref].pads
            if pad.net == "GND"
        ]
        strip = LineString(pads).buffer(0.25)
        for layer in ("gtl", "g1"):
            require(
                any(area.covers(strip) for area in copper[layer].by_net["GND"]),
                f"Keep a direct 0.50 mm C34 to R35 ground path on {layer}",
            )


def signal_return_vias(
    board: Board,
    copper: Copper,
    ground_hole: Callable[[tuple[float, float]], BaseGeometry],
    report: Path,
    stitches: Stitches | None = None,
) -> dict[tuple[str, Point], tuple[float, float]]:
    """Find ordinary ground vias with direct access on all three drilled layers."""
    posts = {}
    endpoints = []
    # C3 and S3 share the 0.73 mm allowance for the motor trace at the via.
    phase_width = R5_PHASE_WIDTH_MM if board.name == "PCW-MC-R5" else 0.73
    for via in children(board.tree, "via"):
        (net,) = values(via, "net")
        xy = point_value(via, "at")
        at = Point(xy)
        radius = values(via, "size")[0] / 2
        if net == "GND":
            posts[at] = (ground_hole(xy), radius)
        elif net not in {"V12", "V3V3"}:
            opening = via_opening(net, at, radius, phase_width)
            endpoints.append((net, at, opening, MAX_SIGNAL_STITCH_MM))
    signal_count = len(endpoints)
    header_limit = 1.60 if board.name == "PCW-MC-C3" else MAX_STITCH_MM
    for ref in ("J4", "J5"):
        for pad in board.by_ref[ref].pads:
            if pad.net in PHASES:
                endpoints.append(
                    (pad.net, Point(pad.xy), pad_opening(pad), header_limit)
                )

    half = RETURN_WIDTH_MM / 2
    check_ground_pads(board, copper, posts)
    rows = []
    selected = {}
    for net, at, opening, limit in endpoints:
        # R5 must use the same posts selected on the continuous PCB return.
        candidates = posts if stitches is None else map(Point, stitches[net])
        nearby = (pt for pt in candidates if at.distance(pt) <= limit)
        for post in sorted(nearby, key=at.distance):
            # Sweep a straight strip from the clearance edge to the plated
            # wall. Only the return's own drill may interrupt that strip.
            path = LineString([at, post]).difference(opening.buffer(half + 0.01))
            if path.is_empty:
                continue
            hole, radius = posts[post]
            access = path.buffer(half).union(post.buffer(radius - 0.001))
            access = access.difference(hole.buffer(0.001))
            if all(
                any(area.covers(access) for area in copper[layer].by_net["GND"])
                for layer in ("g1", "g2", "gbl")
            ):
                selected[net, at] = (post.x, post.y)
                rows.append(
                    (
                        net,
                        at.x,
                        at.y,
                        post.x,
                        post.y,
                        round(at.distance(post), 4),
                        limit,
                    )
                )
                break
        else:
            raise ValueError(
                f"{net} at {at} needs a clear L2/L3/L4 ground return within {limit} mm"
            )
    if board.name in {"PCW-MC-C3", "PCW-MC-R5"}:
        # The two through-hole pins of a winding share a local return.
        # Every routed L1/L4 transition has its own ground barrel.
        ground_vias = {selected[n, p] for n, p, _, _ in endpoints[:signal_count]}
        require(
            len(ground_vias) == signal_count,
            f"Each {board.name} signal via needs a distinct local stitching via",
        )
    write_csv(
        report,
        ("Net", "X_mm", "Y_mm", "GND_X_mm", "GND_Y_mm", "Distance_mm", "Limit_mm"),
        sorted(rows),
    )
    return selected


def check_l3_returns(
    board: Board,
    copper: Copper,
    stitches: Stitches | None,
    report: Path,
) -> None:
    """Test the selected return paths again on the drilled manufacturing plots."""

    def ground_hole(xy: tuple[float, float]) -> BaseGeometry:
        (i,) = copper["hole"].tree.query(Point(xy), predicate="intersects")
        require(copper["hole"].nets[i] == "GND", f"Missing GND barrel at {xy}")
        hole: BaseGeometry = copper["hole"].tree.geometries[i]
        return hole

    drivers = ("U9", "U10") if board.name == "PCW-MC-01" else ("U8", "U9")
    thermal = {
        part.ref: [ground_hole(p.xy) for p in part.pads if p.kind == "thru_hole"]
        for part in board.footprints
        if part.ref in drivers
    }
    lines = defaultdict(list)
    for track in board.tracks:
        if track.layer == "B.Cu":
            lines[track.net].append(LineString(track.ends))
    holes_by_net = copper["hole"].by_net
    local = None
    if stitches is not None:
        require(
            lines.keys() == stitches.keys() == REAR_SIGNALS, "Review CAM return nets"
        )
    if board.name in LOCAL_RETURN_BOARDS:
        local = signal_return_vias(
            board, copper, ground_hole, report.with_name("signal-returns.csv"), stitches
        )
    rails = union_all(copper["g2"].by_net["V12"] + copper["g2"].by_net["V3V3"])
    rows = []
    crossings: list[tuple[str, BaseGeometry, list[BaseGeometry], BaseGeometry]] = []
    for net in sorted(lines):
        rear = union_all(copper["gbl"].by_net[net])
        terminals = holes_by_net[net]
        if board.name == "PCW-MC-S3" and net == "ACT_OE_N":
            # The front section through U6 separates two independent L4
            # crossings. Check each against its own drilled L3 return.
            spans = get_parts(rear)
            require(len(spans) == 2 and len(terminals) == 4, "Review OE_N crossings")
            for span in spans:
                barrels = [hole for hole in terminals if span.distance(hole) <= 0.001]
                tracks = [line for line in lines[net] if span.intersects(line)]
                require(len(tracks) == 1, "Expected one straight OE_N trace per span")
                crossings.append((net, span, barrels, tracks[0]))
        else:
            crossings.append((net, rear, terminals, union_all(lines[net])))

    ground = copper["g2"].by_net["GND"]

    @cache
    def inset(region: BaseGeometry, radius: float) -> BaseGeometry:
        """Erode each drilled L3 island once per required corridor width."""
        return region.buffer(-radius, quad_segs=32)

    for net, rear, terminals, route in crossings:
        gap = rear.distance(rails)
        require(gap > 0, f"{net} on L4 crosses L3 supply copper")
        # Only the terminal lands and their 0.20 mm clearance may interrupt
        # the projection. Allow 10 µm for KiCad's polygonal clearance arcs.
        lands = copper["g2"].by_net[net]
        # A via with unused inner lands removed clears the drill by 0.30 mm.
        expected = len(stitches[net]) if stitches is not None else 2
        if board.name == "PCW-MC-C3" and net == "TMC_BUS":
            expected = 3  # One plated Y junction and two driver connections.
        require(
            len(terminals) == expected, f"Expected {expected} L4 terminals for {net}"
        )
        clearance: BaseGeometry = union_all(lands).buffer(0.21, quad_segs=32)
        for terminal in terminals:
            if not any(land.distance(terminal) <= 0.001 for land in lands):
                clearance = clearance.union(terminal.buffer(0.31, quad_segs=32))
        projected = rear.difference(clearance)
        region = next((area for area in ground if area.covers(projected)), None)
        if region is None or projected.is_empty:
            raise ValueError(f"{net} lost full-width L3 ground on the drilled plots")
        margin = 0.10
        if board.name == "PCW-MC-R5":
            # The long direction crossing and three-way UART need wider returns.
            return_width = 1.00 if net in {"TMC_BUS", "X_DIR"} else RETURN_WIDTH_MM
            if net == "DRV_DISABLE_CMD":
                margin = 0.05
        elif board.name == "PCW-MC-C3" and net not in PHASES:
            return_width = 1.00
        else:
            return_width = 0.60 if local is not None else RETURN_WIDTH_MM

        points = []
        if local is not None:
            # Only this net's terminal clearances may cut the ground margin.
            require(
                region.covers(rear.buffer(margin, quad_segs=32).difference(clearance)),
                f"{net} lost its {margin:.2f} mm L3 ground margin along the L4 trace",
            )
            # ACT_OE_N has two spans. Match the actual drills, not just the net.
            for terminal in terminals:
                (pin,) = (p for n, p in local if n == net and terminal.covers(p))
                points.append(local.pop((net, pin)))
            if stitches is not None:
                require(
                    sorted(points) == sorted(stitches[net]),
                    f"{net} drilled returns differ from the PCB stitching vias",
                )
        else:
            # MC-01 uses the nearest ground barrel on this L3 island.
            contacts = [
                hole for hole in holes_by_net["GND"] if region.distance(hole) <= 0.001
            ]
            for terminal in terminals:
                nearest = min(
                    (hole.centroid for hole in contacts), key=terminal.centroid.distance
                )
                require(
                    terminal.centroid.distance(nearest) <= MAX_STITCH_MM + 0.001,
                    f"Missing local ground return for {net} at {terminal.centroid}",
                )
                points.append((nearest.x, nearest.y))
        # A disc inside one connected corridor must reach each plated wall.
        # Use the same 1 µm wall tolerance as connected_regions.
        half = return_width / 2
        holes = [ground_hole(xy) for xy in points]
        corridor = inset(region, half).intersection(route.buffer(MAX_STITCH_MM))
        require(
            len(holes) == len(terminals)
            and all(region.distance(h) <= 0.001 for h in holes)
            and any(
                all(path.distance(h) <= half + 0.001 for h in holes)
                for path in get_parts(corridor)
                if path.geom_type == "Polygon"
            ),
            f"{net} lost its {return_width} mm L3 path between GND barrels",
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
                return_width,
                driver,
            )
        )
    require(not local, f"Unverified signal transitions: {local}")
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
    owners: dict[Node, str] = {}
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
                # The barrel jack's four mechanical tabs share the same NC pin number.
                if pin == (
                    "J2" if board.name == "PCW-MC-S3" else "J3",
                    "3",
                ) and net.startswith("unconnected-"):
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
    copper = {
        layer: CopperLayer(tree, [owners[groups[layer, i]] for i in range(len(tree))])
        for layer, tree in trees.items()
    }
    if board.name in LOCAL_RETURN_BOARDS:
        check_top_returns(board, copper)
    if board.name in {"PCW-MC-C3", "PCW-MC-R5"}:
        check_l3_supplies(copper)
    if board.name == "PCW-MC-C3":
        check_c3_track_gaps(board, copper, report.with_name("track-gaps.csv"))
        check_c3_power(copper)
    check_l3_returns(board, copper, stitches, report.with_name("cam-returns.csv"))
    check_via_gaps(board, pth, copper, plots, report.with_name("via-gaps.csv"))

    nets = sorted({n for n in expected.values() if not n.startswith("unconnected-")})
    nearest = closest_copper(copper, plots)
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
        **check_usb_copper(board, copper),
        **usb_sections(board, copper, plots),
    }
