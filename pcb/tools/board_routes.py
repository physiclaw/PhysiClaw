"""Resolve the physical endpoints of selectable top and bottom copper runs."""

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

from pcb.tools.kicad_board import Board, Point, children, point_value, values

type Segment = tuple[Point, Point, float]  # Start, end and copper width in mm.


@dataclass
class Route:
    layer: str
    net: str
    segments: list[Segment]
    ends: list[str]
    start_count: int = 1

    @property
    def tips(self) -> tuple[Point, Point]:
        return self.segments[0][0], self.segments[-1][1]

    def contact_points(self) -> Iterator[tuple[str, Point]]:
        """A short run inside one pad touches that pad at both ends."""
        start, end = self.tips
        for i, key in enumerate(self.ends):
            yield key, start if i < self.start_count else end
        if len(self.ends) == 1:
            yield self.ends[0], end

    @cached_property
    def length(self) -> float:
        return sum(math.dist(a, b) for a, b, _ in self.segments)


def pad_id(ref: str | None, index: int) -> str:
    return f"pad-{ref}-{index}"


def board_routes(board: Board) -> tuple[list[Route], dict[str, tuple[Point, str]]]:
    layers = ("B.Cu", "F.Cu")
    points = defaultdict(set)
    pads = defaultdict(list)
    vias = defaultdict(list)
    tracks = defaultdict(list)
    markers: dict[str, tuple[Point, str]] = {}
    for fp in board.footprints:
        for i, pad in enumerate(fp.pads):
            for layer in layers:
                if pad.net and pad.on_layer(layer):
                    key = layer, pad.net
                    points[key].add(pad.xy)
                    pads[key].append((pad_id(fp.ref, i), pad))
    for i, via in enumerate(children(board.tree, "via")):
        xy = point_value(via, "at")
        net = values(via, "net")[0]
        for layer in values(via, "layers"):
            key = layer, net
            points[key].add(xy)
            vias[key, xy].append(f"via-{i}")
    for layer, net, start, end, width in board.tracks:
        if layer in layers:
            tracks[layer, net].append((start, end, width))
            points[layer, net].update((start, end))

    routes: list[Route] = []
    for key, tracks_on_net in sorted(tracks.items()):
        segments: list[Segment] = []
        incident = defaultdict(list)
        for start, end, width in tracks_on_net:
            # KiCad can place a pad or a branch in the middle of a straight segment.
            dx, dy = end[0] - start[0], end[1] - start[1]
            if start == end:
                continue
            length_squared = dx * dx + dy * dy
            tolerance = 1e-6 * math.hypot(dx, dy)
            interior = []
            for point in points[key]:
                x, y = point[0] - start[0], point[1] - start[1]
                along = dx * x + dy * y
                if 0 < along < length_squared and abs(dx * y - dy * x) <= tolerance:
                    interior.append((along, point))
            path = [start, *(p for _, p in sorted(interior)), end]
            for a, b in pairwise(path):
                incident[a].append(len(segments))
                incident[b].append(len(segments))
                segments.append((a, b, width))

        stops = {}
        for xy, edges in incident.items():
            contacts = [pid for pid, pad in pads[key] if pad.edge_distance(xy) <= 1e-6]
            contacts.extend(vias.get((key, xy), ()))
            if not contacts:
                if len(edges) == 2:
                    continue
                marker = f"node-{len(markers)}"
                markers[marker] = xy, "Junction" if len(edges) > 2 else "Trace end"
                contacts.append(marker)
            stops[xy] = contacts

        # Walk from a contact so the lines and their endpoint IDs share an
        # order, even when individual KiCad segments were drawn backwards.
        seen = set()
        runs = {}
        starts = dict.fromkeys([*stops, *incident])
        for start in starts:  # Include closed loops with no contacts last.
            for edge in incident[start]:
                if edge in seen:
                    continue
                run = []
                index = edge
                xy = start
                while edge not in seen:
                    seen.add(edge)
                    index = min(index, edge)
                    a, b, width = segments[edge]
                    other = b if xy == a else a
                    run.append((xy, other, width))
                    xy = other
                    if xy in stops:
                        break
                    first, second = incident[xy]
                    edge = second if edge == first else first
                origin = stops.get(start, [])
                ends = list(dict.fromkeys(origin + stops.get(xy, [])))
                runs[index] = Route(*key, run, ends, len(origin))
        # Preserve the original pick and paint order at crossings.
        routes.extend(runs[i] for i in sorted(runs))
    return routes, markers


def _in_fill(point: Point, outline: Sequence[Point]) -> bool:
    """Use even-odd crossings so retraced edges around KiCad cutouts cancel."""
    x, y = point
    inside = False
    u, v = outline[-1]
    for a, b in outline:
        if (v > y) != (b > y) and x < u + (a - u) * (y - v) / (b - v):
            inside = not inside
        u, v = a, b
    return inside


def surface_supplies(board: Board) -> Iterator[tuple[str, str, list[Point]]]:
    """Use the same filled polygons for route connectivity and the reference map."""
    for zone in children(board.tree, "zone"):
        (net,) = values(zone, "net", [""])
        if net in {"V12", "V3V3"}:
            for poly in children(zone, "filled_polygon"):
                (layer,) = values(poly, "layer")
                if layer in {"F.Cu", "B.Cu"}:
                    yield net, layer, [(x, y) for _, x, y in values(poly, "pts")]


def trace_connections(board: Board, routes: Sequence[Route]) -> dict[int, int]:
    """Follow drawn copper through shared contacts up to a plane connection."""
    plane_layers = defaultdict(set)
    for zone in children(board.tree, "zone"):
        for net in values(zone, "net", []):
            plane_layers[net].update(
                values(zone, "layer", []) or values(zone, "layers", [])
            )
    surface_fills = defaultdict(list)
    for net, layer, polygon in surface_supplies(board):
        surface_fills[net, layer].append(polygon)
    # A cross feed linking only plated holes is not a plane for surface
    # components. End branches at pads on layers that supply SMD lands.
    for (net, layer), polygons in surface_fills.items():
        if not any(
            pad.net == net
            and pad.kind == "smd"
            and pad.on_layer(layer)
            and any(_in_fill(pad.xy, polygon) for polygon in polygons)
            for fp in board.footprints
            for pad in fp.pads
        ):
            plane_layers[net].discard(layer)
    pads_off_plane = {
        pad_id(fp.ref, i)
        for fp in board.footprints
        for i, pad in enumerate(fp.pads)
        if pad.net in plane_layers
        and not any(pad.on_layer(layer) for layer in plane_layers[pad.net])
    }
    touching = defaultdict(list)
    for i, route in enumerate(routes):
        for contact in route.ends:
            if (
                route.net not in plane_layers
                or contact.startswith("node-")
                or contact in pads_off_plane
            ):
                touching[contact].append(i)

    connections = {}
    for start in range(len(routes)):
        if start in connections:
            continue
        pending = [start]
        while pending:
            i = pending.pop()
            if i in connections:
                continue
            connections[i] = start
            for contact in routes[i].ends:
                # Each physical contact belongs to one net. Expand it just once.
                pending.extend(touching.pop(contact, ()))
    return connections
