"""Resolve the physical endpoints of selectable top and bottom copper runs."""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from pcb.tools.kicad_board import Board, Point, children, point_value, values


@dataclass
class Route:
    layer: str
    net: str
    segments: list[tuple[Point, Point, float]]
    ends: list[str]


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
    for seg in children(board.tree, "segment"):
        layer = values(seg, "layer")[0]
        if layer in layers:
            key = layer, values(seg, "net")[0]
            start, end = (point_value(seg, attr) for attr in ("start", "end"))
            tracks[key].append((start, end, values(seg, "width")[0]))
            points[key].update((start, end))

    routes = []
    for key, tracks_on_net in sorted(tracks.items()):
        segments: list[tuple[Point, Point, float]] = []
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

        # Bends and changes in track width belong to one run. Stop at every contact.
        seen = set()
        for index in range(len(segments)):
            if index in seen:
                continue
            run, ends, pending = [], [], [index]
            while pending:
                edge = pending.pop()
                if edge in seen:
                    continue
                seen.add(edge)
                segment = segments[edge]
                run.append(segment)
                a, b, _ = segment
                for xy in (a, b):
                    if xy in stops:
                        ends.extend(stops[xy])
                    else:
                        pending.extend(incident[xy])
            routes.append(Route(*key, run, list(dict.fromkeys(ends))))
    return routes, markers


def trace_connections(board: Board, routes: Sequence[Route]) -> dict[int, int]:
    """Follow drawn copper through shared contacts up to a plane connection."""
    plane_layers = defaultdict(set)
    for zone in children(board.tree, "zone"):
        for net in values(zone, "net", []):
            plane_layers[net].update(
                values(zone, "layer", []) or values(zone, "layers", [])
            )
    # A surface pad on an inner-plane supply is still part of the drawn branch.
    # Its different trace ends can meet anywhere on the same copper land.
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
