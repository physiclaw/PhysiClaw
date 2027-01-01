"""Generate board inspection drawings from the checked KiCad and CAM data."""

import csv
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import chain, pairwise
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

from pcb.tools.board_data import (
    THERMAL_DRILL_MM,
    CappedDrill,
    drill_hit,
    read_drill,
    require,
)
from pcb.tools.kicad_board import (
    Board,
    Footprint,
    Pad,
    Point,
    SExpr,
    children,
    fabrication_shapes,
    rotate,
    values,
)

type Line = tuple[Point, Point]

type Box = tuple[float, float, float, float]
type _LabelPosition = tuple[Box, Line | None]

SVG = "{http://www.w3.org/2000/svg}"
PAPER = "#f8fafc"
TEXT = "#172438"
COPPER_COLOURS = {
    "F.Cu": "#a23443",
    "In1.Cu": "#315783",
    "In2.Cu": "#89591c",
    "B.Cu": "#1b6b61",
}
LABEL_OFFSETS = sorted(
    ((i * 0.2, j * 0.2) for i in range(-22, 23) for j in range(-22, 23)),
    key=lambda point: point[0] ** 2 + point[1] ** 2,
)
# Bias component captions toward the package axes, then the nearest free space.
REFERENCE_OFFSETS = sorted(
    LABEL_OFFSETS, key=lambda p: math.hypot(*p) + (0.6 if all(p) else 0)
)
REFERENCE_COLOURS = {"R": "#914009", "C": "#006d70"}
CAPTION_SIZE = 1.55


def draw(
    parent: ET.Element, tag: str, *, behind: object = False, **attributes: object
) -> ET.Element:
    attrs = {name.replace("_", "-"): str(value) for name, value in attributes.items()}
    element = ET.Element(SVG + tag, attrs)
    if behind:
        parent.insert(0, element)
    else:
        parent.append(element)
    return element


def text(
    parent: ET.Element,
    x: float,
    y: float,
    message: str,
    *,
    size: float = 1.6,
    colour: str = TEXT,
    **attributes: object,
) -> None:
    draw(
        parent, "text", x=x, y=y, fill=colour, font_size=size, **attributes
    ).text = message


def boxes_overlap(first: Box, second: Box, margin: float = 0) -> bool:
    a, b, c, d = first
    u, v, q, r = second
    return a - margin < q and c + margin > u and b - margin < r and d + margin > v


def lines_intersect(first: Line, second: Line) -> bool:
    def side(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    a, b = first
    c, d = second
    for axis in (0, 1):
        first_min, first_max = sorted((a[axis], b[axis]))
        second_min, second_max = sorted((c[axis], d[axis]))
        if first_max < second_min or second_max < first_min:
            return False
    return side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0


def line_intersects_box(line: Line, box: Box) -> bool:
    a, b, c, d = box
    (x1, y1), (x2, y2) = line
    if max(x1, x2) < a or min(x1, x2) > c or max(y1, y2) < b or min(y1, y2) > d:
        return False
    corners = ((a, b), (c, b), (c, d), (a, d))
    return any(a <= x <= c and b <= y <= d for x, y in line) or any(
        lines_intersect(line, edge)
        for edge in zip(corners, corners[1:] + corners[:1], strict=True)
    )


def box_inside(inner: Box, outer: Box, margin: float = 0) -> bool:
    a, b, c, d = inner
    return (
        outer[0] + margin <= a
        and c <= outer[2] - margin
        and outer[1] + margin <= b
        and d <= outer[3] - margin
    )


def nearest_point(box: Box, x: float, y: float) -> Point:
    left, top, right, bottom = box
    return min(max(x, left), right), min(max(y, top), bottom)


def place_labels(
    panel: ET.Element,
    anchors: Sequence[tuple[float, float, str]],
    bounds: Box,
    *,
    size: float,
    clearance: float,
    spacing: float,
    artwork: Sequence[Box],
    leader_obstacles: Mapping[str, Sequence[Box]] | None = None,
    footprint_boxes: Mapping[str, Box] | None = None,
    preferred_offsets: Mapping[str, Point] | None = None,
    captions: Mapping[str, str] | None = None,
) -> None:
    """Place horizontal captions inside their package or in clear space nearby."""
    captions = captions or {}
    preferred_offsets = preferred_offsets or {}
    leader_obstacles = leader_obstacles or {}
    left, top, width, height = bounds
    frame = left, top, left + width, top + height
    if footprint_boxes is not None:
        leaders = None
        grid = REFERENCE_OFFSETS
        occupied = footprint_boxes
    else:
        leaders = draw(panel, "g", stroke="#64748b", stroke_width=size * 0.1)
        grid = LABEL_OFFSETS
        occupied = {
            label: (x - clearance, y - clearance, x + clearance, y + clearance)
            for x, y, label in anchors
        }
    labels = draw(panel, "g", font_weight="bold")
    centers = {label: (x, y) for x, y, label in anchors}
    layouts: dict[str, list[_LabelPosition]] = {}
    priorities = {}
    extents = {}
    for x, y, label in anchors:
        body = footprint_boxes[label] if footprint_boxes is not None else None
        if body is None:
            w = size * (0.70 * len(label) + 0.26 + 0.2 * label.count("W"))
            h = size * 1.24
        else:
            # Reserve the cap height and tabular digits, without a descender
            # row. The gap to the next label is accounted for separately.
            digits = sum(char.isdigit() for char in label)
            w = size * (
                0.14
                + 0.57 * digits
                + 0.76 * (len(label) - digits)
                + 0.2 * label.count("W")
            )
            h = size * 0.82
        if caption := captions.get(label):
            w = max(CAPTION_SIZE * w / size, 0.78 * len(caption))
            h = 2.9
        rx, ry = 4.4 + w / 2, 4.4 + h / 2
        extent = x - rx, y - ry, x + rx, y + ry
        extents[label] = extent
        neighbours = [
            box
            for ref, box in occupied.items()
            if ref != label and boxes_overlap(extent, box, spacing)
        ]
        ink = [box for box in artwork if boxes_overlap(extent, box)]
        leader_boxes = neighbours + [
            box
            for box in leader_obstacles.get(label, ())
            if boxes_overlap(extent, box, spacing) and not box_inside((x, y, x, y), box)
        ]
        choices: list[_LabelPosition] = []
        tight: list[_LabelPosition] = []
        free = close = 0
        preferred = preferred_offsets.get(label)
        offsets = chain((preferred,), grid) if preferred else grid
        for dx, dy in offsets:
            a, b = x + dx - w / 2, y + dy - h / 2
            box = a, b, a + w, b + h
            if not box_inside(box, frame) or any(
                boxes_overlap(box, n, spacing) for n in neighbours
            ):
                continue
            if any(boxes_overlap(box, stroke) for stroke in ink):
                continue
            if body is not None and box_inside(box, body, clearance):
                # A corner label tucked against a symbol is harder to identify
                # than an external label with a leader.
                if math.hypot(dx, dy) > size / 2:
                    continue
                choices = [(box, None)]
                break
            if boxes_overlap(box, occupied[label], spacing):
                continue
            free += 1
            close += dx * dx + dy * dy < 6
            end = nearest_point(box, x, y)
            start = (x, y) if body is None else nearest_point(body, *end)
            line = start, end
            if any(line_intersects_box(line, obstacle) for obstacle in leader_boxes):
                continue
            # Leave enough leader to see which part the label belongs to.
            if body is not None and (dx, dy) != preferred and math.dist(*line) < 0.30:
                tight.append((box, line))
            else:
                choices.append((box, line))
        layouts[label] = choices + tight
        priorities[label] = free, close

    # Reserve scarce positions first. In the component map an occupied position
    # can confine the next part in the same row, so update its priority as we go.
    remaining = {
        ref: layouts[ref] for ref in sorted(layouts, key=priorities.__getitem__)
    }
    while remaining:
        label = (
            min(remaining, key=lambda ref: len(remaining[ref]))
            if footprint_boxes is not None
            else next(iter(remaining))
        )
        choices = remaining.pop(label)
        if not choices:
            raise ValueError(f"Could not place review label {label}")
        box, leader = choices[0]
        a, b, c, d = box
        x, y = centers[label]
        cx, cy = (a + c) / 2, (b + d) / 2
        item = draw(
            labels,
            "g",
            data_label=label,
            data_anchor=f"{x:g} {y:g}",
            data_box=f"{a:.6f} {b:.6f} {c:.6f} {d:.6f}",
        )
        if caption := captions.get(label):
            text(item, cx, cy - 0.12, label, size=CAPTION_SIZE, text_anchor="middle")
            text(
                item,
                cx,
                cy + 1.23,
                caption,
                size=1.0,
                colour="#45617b",
                text_anchor="middle",
            )
        else:
            baseline = b + size * 0.97 if footprint_boxes is None else cy + size * 0.36
            text(item, cx, baseline, label, size=size, text_anchor="middle")
        if leader is None:
            continue
        (sx, sy), (ex, ey) = leader
        if leaders is not None:
            draw(leaders, "line", x1=sx, y1=sy, x2=ex, y2=ey)
            draw(leaders, "circle", cx=x, cy=y, r=size * 0.12, fill="#64748b")
        else:
            # Stop short of the glyph and include the leader in the hover target.
            gap = min(0.5, 0.09 / math.dist(*leader))
            colour = REFERENCE_COLOURS.get(label[0], "#475569")
            draw(
                item,
                "line",
                data_for=label,
                x1=sx,
                y1=sy,
                x2=ex + gap * (sx - ex),
                y2=ey + gap * (sy - ey),
                stroke=colour,
                stroke_width=size * 0.1,
            )
            draw(item, "circle", cx=sx, cy=sy, r=0.09, fill=colour)
        extent = min(a, sx), min(b, sy), max(c, sx), max(d, sy)
        for ref, options in remaining.items():
            if not boxes_overlap(extent, extents[ref], spacing):
                continue
            remaining[ref] = [
                (other, other_line)
                for other, other_line in options
                if not boxes_overlap(box, other, spacing)
                and not line_intersects_box(leader, other)
                and (
                    other_line is None
                    or not (
                        line_intersects_box(other_line, box)
                        or lines_intersect(leader, other_line)
                    )
                )
            ]


def component_boxes(board: Board, bounds: Box) -> dict[str, Box]:
    """Locate each visible package in the coordinate system of the KiCad plot."""
    x0, y0, _, _ = bounds
    boxes = {}
    for node, fp in board.footprint_items():
        corners = [
            rotate(x, y, fp.angle)
            for _, points in fabrication_shapes(node, fp.layer[0] + ".Fab")
            for x, y in points
        ]
        if corners:
            xs, ys = zip(*corners, strict=True)
            x, y = fp.xy
            box = x + min(xs), y + min(ys), x + max(xs), y + max(ys)
        else:
            lands = [pad.bounds(pad.size) for pad in fp.pads] or [(*fp.xy, *fp.xy)]
            left, top, right, bottom = zip(*lands, strict=True)
            box = min(left), min(top), max(right), max(bottom)
        a, b, c, d = box
        boxes[fp.ref] = a - x0, b - y0, c - x0, d - y0
    return boxes


def sheet(
    title: str, detail: str, width: float, height: float, *, title_size: float = 3
) -> ET.Element:
    ET.register_namespace("", SVG[1:-1])
    svg = ET.Element(
        SVG + "svg",
        {
            "width": f"{width:g}mm",
            "height": f"{height:g}mm",
            "viewBox": f"0 0 {width:g} {height:g}",
            "font-family": "sans-serif",
        },
    )
    draw(svg, "title").text = title
    draw(svg, "rect", width=width, height=height, fill=PAPER)
    text(svg, 4, 6, title, size=title_size, font_weight="bold")
    text(svg, 4, 9.5, detail, colour="#475569")
    return svg


def save(svg: ET.Element, path: Path) -> None:
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def shapes(svg: ET.Element) -> list[ET.Element]:
    return [node for node in svg if node.tag not in {SVG + "title", SVG + "desc"}]


def board_edges(board: Board) -> list[tuple[list[float], list[float]]]:
    return [
        (values(node, "start"), values(node, "end"))
        for node in children(board.tree, "gr_line")
        if values(node, "layer") == ["Edge.Cuts"]
    ]


def drill_map(
    out: Path,
    cam: Path,
    capped: AbstractSet[CappedDrill],
    edges: Iterable[tuple[Sequence[float], Sequence[float]]],
    bounds: Box,
    board: Board,
) -> None:
    x0, y0, w, h = bounds
    svg = sheet(
        "Drill and slot map",
        "Top view · Actual drill sizes · Millimetres",
        max(w, 70) + 8,
        h + 24,
    )
    panel = draw(
        svg, "g", transform=f"translate({4 - x0 + max(0, (70 - w) / 2)} {14 - y0})"
    )
    for (x1, y1), (x2, y2) in edges:
        draw(
            panel,
            "line",
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stroke="#64748b",
            stroke_width=0.13,
        )
    counts = {}
    capped_hits = {drill_hit((x, y), (x, y), d) for x, y, d in capped}
    plated_slots = 0
    for kind, colour in (("PTH", "#315783"), ("NPTH", "#74479b")):
        holes = read_drill(next(cam.glob(f"*-{kind}.drl")))
        counts[kind] = len(holes)
        for start, end, diameter in holes:
            if start == end:
                ink = (
                    "#a65c13"
                    if kind == "PTH" and (start, end, diameter) in capped_hits
                    else colour
                )
                hole = draw(
                    panel, "circle", cx=start[0], cy=start[1], r=diameter / 2, fill=ink
                )
            else:
                plated_slots += kind == "PTH"
                hole = draw(
                    panel,
                    "line",
                    x1=start[0],
                    y1=start[1],
                    x2=end[0],
                    y2=end[1],
                    stroke=colour,
                    stroke_width=diameter,
                    stroke_linecap="round",
                )
            length = diameter + math.dist(start, end)
            draw(hole, "title").text = f"{kind} · {diameter:g} × {length:g} mm"
    for footprint in board.footprints:
        if footprint.ref.startswith("J"):
            slot_pads = [pad for pad in footprint.pads if pad.drill[0] != pad.drill[1]]
            if slot_pads:
                # Label the inboard end of the slots on either connector edge.
                on_left = footprint.xy[0] < x0 + w / 2
                x, y = min(
                    (pad.xy for pad in slot_pads),
                    key=lambda p: abs(p[0] - (x0 + w / 2)),
                )
                text(
                    panel,
                    x + 1 if on_left else x - 1,
                    y - 0.7,
                    footprint.ref,
                    size=1.25,
                    text_anchor="start" if on_left else "end",
                    font_weight="bold",
                )
    text(
        svg, 4, h + 20, f"PTH {counts['PTH']} ({plated_slots} slots)", colour="#315783"
    )
    text(svg, 33, h + 20, f"NPTH ({counts['NPTH']})", colour="#74479b")
    text(svg, 48, h + 20, f"Fill and cap ({len(capped)})", colour="#a65c13")
    save(svg, out / "drill-and-slot-map.svg")


def append_artwork(
    panel: ET.Element, original: ET.Element, colour: str | None = None
) -> None:
    for element in shapes(original):
        panel.append(element)
        if colour:
            for node in element.iter():
                if style := node.get("style"):
                    node.set("style", style.replace("#000000", colour))


def plot_panel(
    svg: ET.Element,
    source: Path,
    x: float,
    y: float,
    width: float,
    height: float,
    viewbox: str | None = None,
    colour: str | None = None,
) -> ET.Element:
    original = ET.parse(source).getroot()
    panel = draw(
        svg,
        "svg",
        x=x,
        y=y,
        width=width,
        height=height,
        viewBox=viewbox or original.get("viewBox"),
    )
    append_artwork(panel, original, colour)
    return panel


def artwork_boxes(panel: Iterable[ET.Element]) -> Iterator[Box]:
    """Reserve space for fabrication strokes, routing, and pad markers."""
    supported_shapes = {SVG + "circle", SVG + "line", SVG + "path"}
    for group in panel:
        for shape in group if group.tag == SVG + "g" else (group,):
            if shape.tag not in supported_shapes:
                continue
            style = shape.get("style", group.get("style", ""))
            stroke = re.search(r"stroke-width:\s*([\d.]+)", style)
            pad = (
                0.09 + float(stroke[1] if stroke else shape.get("stroke-width", 0)) / 2
            )
            if shape.tag == SVG + "circle":
                x, y, radius = (float(shape.attrib[key]) for key in ("cx", "cy", "r"))
                if shape.get("fill", "none") != "none":
                    reach = radius + pad
                    yield x - reach, y - reach, x + reach, y + reach
                    continue
                samples = max(12, math.ceil(math.tau * radius / 0.2))
                points = [
                    (x + radius * math.cos(angle), y + radius * math.sin(angle))
                    for angle in (math.tau * i / samples for i in range(samples))
                ]
                points.append(points[0])
            elif shape.tag == SVG + "line":
                points = [
                    (float(shape.attrib["x" + end]), float(shape.attrib["y" + end]))
                    for end in ("1", "2")
                ]
            else:
                # KiCad emits straight strokes and polygons for these outlines.
                path = shape.attrib["d"]
                coords = [
                    float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", path)
                ]
                points = list(zip(coords[::2], coords[1::2], strict=True))
                if "Z" in path:
                    points.append(points[0])
                if "fill:none" not in style:
                    xs, ys = zip(*points, strict=True)
                    yield min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
                    continue
            yield from stroke_boxes(points, pad)


def stroke_boxes(points: Iterable[Sequence[float]], pad: float) -> Iterator[Box]:
    """Conservative ink bounds along a polyline, including diagonal strokes."""
    for (x, y), (u, v) in pairwise(points):
        steps = (
            math.ceil(max(abs(x - u), abs(y - v)) / 0.18) if x != u and y != v else 1
        )
        samples = (
            (x + (u - x) * i / steps, y + (v - y) * i / steps) for i in range(steps + 1)
        )
        for (x1, y1), (x2, y2) in pairwise(samples):
            yield (
                min(x1, x2) - pad,
                min(y1, y2) - pad,
                max(x1, x2) + pad,
                max(y1, y2) + pad,
            )


def mounting_pads(board: Board) -> Iterator[Pad]:
    return (
        pad
        for footprint in board.footprints
        for pad in footprint.pads
        if min(pad.drill) >= 3
    )


C3_TOP_RAIL = 15
# CNC windows measured from the finished PCB's upper left corner, Y down.
# Include the perimeter milling channel in each window's full depth.
C3_RAIL_WINDOWS: dict[str, Box] = {
    "U3": (16.5, -7.5, 35.5, 0),
    "J1": (50, 6, 53, 20),
    "J3": (50, 27.3, 53, 42.3),
}


def panel_drawing(path: Path, board: Board, bounds: Box) -> None:
    """Draw the proposed one-board SMT panel for JLC CAM."""
    x0, y0, width, height = bounds
    c3 = board.name == "PCW-MC-C3"
    top_rail = C3_TOP_RAIL if c3 else 10
    bottom_rail = 10
    side_rail = max(0, (70 - width) / 2)
    scale, font_size, label_gap = (24, 36, 26) if side_rail else (16, 26, 19)
    left, top = 128, 120
    panel_height = height + top_rail + bottom_rail
    panel_width = width + 2 * side_rail
    right = left + round(panel_width * scale)
    bottom = top + round(panel_height * scale)
    board_left, board_right = left + side_rail * scale, right - side_rail * scale
    board_top, board_bottom = top + top_rail * scale, bottom - bottom_rail * scale
    outline = board_left, board_top, board_right, board_bottom
    image = Image.new("RGB", (right + 135, bottom + (350 if c3 else 96)), "white")
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=font_size)
    ink = "#263840"
    score = "#4b6979"
    copper = "#9b571b"
    land = "#91a49d"

    def board_point(x: float, y: float) -> Point:
        return board_left + (x - x0) * scale, board_top + (y - y0) * scale

    def pad_box(pad: Pad, size: Point) -> Box:
        x1, y1, x2, y2 = pad.bounds(size)
        return (*board_point(x1, y1), *board_point(x2, y2))

    top_pads = (
        pad
        for footprint in board.footprints
        for pad in footprint.pads
        if pad.on_layer("F.Cu")
    )
    pen.rectangle(
        (left, top, right, bottom), fill="#ccdbe6" if side_rail else "#dce4e9"
    )
    if side_rail:
        pen.rectangle(outline, fill="#e8f5f0", outline="#146b5a", width=5)
        for pad in top_pads:
            pen.rounded_rectangle(
                pad_box(pad, pad.size), radius=pad.radius * scale, fill=land
            )
            drill = min(pad.drill)
            if drill > THERMAL_DRILL_MM:
                pen.rounded_rectangle(
                    pad_box(pad, pad.drill),
                    radius=drill * scale / 2,
                    fill="white",
                    outline=ink,
                    width=2,
                )
    else:
        pen.rectangle(outline, fill="#f4f8f7")
        for pad in top_pads:
            x, y = board_point(*pad.xy)
            w, h = (v * scale / 2 for v in pad.size)
            if pad.shape == "circle":
                pen.ellipse((x - w, y - h, x + w, y + h), fill=land)
            else:
                corners = [
                    rotate(u, v, pad.angle)
                    for u, v in ((-w, -h), (w, -h), (w, h), (-w, h))
                ]
                pen.polygon([(x + u, y + v) for u, v in corners], fill=land)

        for y in (board_top, board_bottom):
            for x in range(left, right, 22):
                pen.line((x, y, min(x + 13, right), y), fill=score, width=3)
    pen.rectangle((left, top, right, bottom), outline=ink, width=3)

    def panel_point(x: float, y: float) -> Point:
        return left + x * scale, top + y * scale

    def rail_circle(
        centre: Point,
        diameter: float,
        *,
        fill: str,
        outline: str | None = None,
        width: int = 1,
    ) -> None:
        cx, cy = centre
        radius = diameter * scale / 2
        pen.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=fill,
            outline=outline,
            width=width,
        )

    if c3:
        column_width = (right - left) / len(C3_RAIL_WINDOWS)
        for column, (ref, window) in enumerate(C3_RAIL_WINDOWS.items()):
            x1, y1, x2, y2 = window
            a, b = panel_point(side_rail + x1, top_rail + y1)
            c, d = panel_point(side_rail + x2, top_rail + y2)
            pen.rectangle((a, b, c, d), fill="white", outline=score, width=3)
            pen.text(((a + c) / 2, (b + d) / 2), ref, anchor="mm", fill=ink, font=font)
            position = f"X {(x1 + x2) / 2:g}" if y1 < 0 else f"Y {(y1 + y2) / 2:g}"
            note = f"{ref}   {x2 - x1:g} x {y2 - y1:g} mm   {position}"
            pen.text(
                (left + column * column_width, bottom + 209),
                note,
                fill=ink,
                font=font,
            )
        pen.text(
            (left, bottom + 130),
            "PCW-MC-C3    /    CAM proposal    /    CNC windows before SMT    /    No V-cut",
            fill="#146b5a",
            font=font,
        )
        pen.text(
            (left, bottom + 279),
            "Window centres from PCB top left, X right, Y down (mm). Confirm routed tabs with CAM.",
            font=font,
            fill=score,
        )

    mark_diameter = 1
    mask_diameter = 2
    mark_inset = 3.85
    stagger = 5
    mark_x = 13
    marks = (
        (mark_x, mark_inset),
        (panel_width - mark_x, mark_inset),
        (mark_x + stagger, panel_height - mark_inset),
        (panel_width - mark_x, panel_height - mark_inset),
    )
    for x, y in marks:
        centre = panel_point(x, y)
        rail_circle(centre, mask_diameter, fill="#fff7df", outline=copper, width=2)
        rail_circle(centre, mark_diameter, fill=copper)

    hole_diameter = 2
    hole_x = 4
    holes = (
        (hole_x, top_rail / 2),
        (panel_width - hole_x, top_rail / 2),
        (hole_x, panel_height - bottom_rail / 2),
        (panel_width - hole_x - stagger, panel_height - bottom_rail / 2),
    )
    for x, y in holes:
        rail_circle(
            panel_point(x, y), hole_diameter, fill="white", outline=ink, width=2
        )

    def tick(x: float, y: float) -> None:
        pen.line((x - 5, y + 5, x + 5, y - 5), fill=score, width=2)

    def horizontal_dimensions(y: int, stops: tuple[float, ...], unit: str = "") -> None:
        y1, y2 = (y - 8, top - 8) if y < top else (bottom + 8, y + 8)
        pen.line((left, y, right, y), fill=score, width=2)
        for x in stops:
            pen.line((x, y1, x, y2), fill=score, width=2)
            tick(x, y)
        for start, end in pairwise(stops):
            pen.text(
                ((start + end) / 2, y - label_gap),
                f"{(end - start) / scale:g}{unit}",
                anchor="mm",
                fill=ink,
                font=font,
            )

    def vertical_dimensions(x: int, stops: tuple[float, ...]) -> None:
        if x < left:
            x1, x2 = x - 8, left - 8
            label_x, anchor = x - 13, "rm"
        else:
            x1, x2 = right + 8, x + 8
            label_x, anchor = x + 13, "lm"
        pen.line((x, top, x, bottom), fill=score, width=2)
        for y in stops:
            pen.line((x1, y, x2, y), fill=score, width=2)
            tick(x, y)
        for start, end in pairwise(stops):
            pen.text(
                (label_x, (start + end) / 2),
                f"{(end - start) / scale:g}",
                anchor=anchor,
                fill=ink,
                font=font,
            )

    horizontal_dimensions(bottom + 56, (left, right), " mm" if side_rail else "")
    vertical_dimensions(left - 44, (top, bottom))
    if side_rail:
        horizontal_dimensions(top - 44, (left, board_left, board_right, right))
    vertical_dimensions(right + 44, (top, board_top, board_bottom, bottom))
    image.save(path, quality=94, subsampling=0)


def reference_offsets(bodies: Mapping[str, Box], board: str) -> dict[str, Point]:
    """Align adjacent parts in the drawing. The placer still checks every hint."""
    offsets: dict[str, Point] = {}

    def row(y: float, *refs: str) -> None:
        for ref in refs:
            _, top, _, bottom = bodies[ref]
            offsets[ref] = (0, y - (top + bottom) / 2)

    def pair(left: str, right: str, dy: float, spread: float = 0.27) -> None:
        offsets[left] = (-spread, dy)
        offsets[right] = (spread, dy)

    # Buck output capacitors in physical order.
    left, right = {
        "PCW-MC-01": ("C3", "C4"),
        "PCW-MC-C3": ("C4", "C5"),
        "PCW-MC-R5": ("C4", "C5"),
        "PCW-MC-S3": ("C10", "C9"),
    }[board]
    offsets[left] = (-2.85, 0)
    offsets[right] = (-1.88, 0)

    if board == "PCW-MC-S3":
        # Use the narrow gap between the driver capacitors and C30.
        motor_label_y = (bodies["C29"][3] + bodies["C30"][1]) / 2
        # D1 and D2 form the status column. D3 sits above R11.
        row(-1, "SW1", "C4", "C5", "R13")
        row(bodies["R15"][3] + 0.94, "R15", "R16")
        for ref in ("R13", "R15"):
            offsets[ref] = (-0.2, offsets[ref][1])
        offsets.update(dict.fromkeys(("D3", "D1", "D2"), (2.2, 0)))
        offsets.update(dict.fromkeys(("R9", "R10"), (-2.4, 0)))
        offsets.update(dict.fromkeys(("R7", "R3"), (-0.2, -1.6)))
        offsets["R17"] = (-0.45, 1.6)
        offsets["R18"] = (0, 1.6)
        offsets["C7"] = (0.45, 1.65)
        row(motor_label_y, "C20", "C21", "C22", "C27", "C28", "C29")
    elif board in {"PCW-MC-C3", "PCW-MC-R5"}:
        pair("R1", "R2", 1.6)
        row(-1, "SW1", "C9", "C10")
        if board == "PCW-MC-R5":
            row(0.95, "D1", "C11", "C12", "R10", "D2", "R11")
            y = (bodies["C39"][3] + bodies["C40"][1]) / 2
            row(y, "C31", "C32", "C33", "C37", "C38", "C39")
            pair("R6", "R7", 1.6)
            pair("R8", "R9", -1.6)
            pair("R20", "R21", 1.41, 0.5)
            pair("R28", "R29", 1.6, 0.5)
            offsets.update(dict.fromkeys(("R14", "R15", "C17", "C18"), (2.4, 0)))
            offsets.update(dict.fromkeys(("C27", "C28"), (-2.4, 0)))
            offsets["C2"] = (2, 0)
            offsets["C8"] = (1.65, 0)
            offsets["L3"] = (0.45, 1.29)
            offsets["R23"] = (-1.9, 0)
        else:
            row(0.95, "R7", "D1", "R8")
            y = (bodies["C30"][3] + bodies["C31"][1]) / 2
            row(y, "C21", "C22", "C23", "C28", "C29", "C30")
            # Keep the motor capacitor labels aligned above J5, clear of TP8.
            offsets["C29"] = (-1.35, offsets["C29"][1])
            pair("R5", "R6", 1.6)
            pair("R15", "R16", -1.6)
            pair("R22", "R23", 1.41, 0.5)
            pair("R19", "R20", 1.6, 0.5)
            offsets.update(dict.fromkeys(("R11", "R12"), (2.4, 0)))
            offsets.update(dict.fromkeys(("C18", "C19"), (-2.4, 0)))
            offsets["C3"] = (2, 0)
            offsets["C7"] = (-1.8, 0)
            offsets["R25"] = (-1.9, 0)
        offsets["D6"] = (0, 3.2)
        offsets["R31"] = (0.52, -1.34)
        offsets["U2"] = (0.65, 2.45)
        offsets["U4"] = (0, -2.1)
    else:
        pair("R1", "R2", 1.6)
        motor_label_y = bodies["C35"][3] + 0.94
        row(-1, "SW1", "C8", "C9", "R11", "D1")
        offsets["C8"] = (-0.4, offsets["C8"][1])
        offsets.update(dict.fromkeys(("C10", "C11", "C12"), (2.48, -0.12)))
        offsets["R15"] = (1.2, 1.4)
        offsets["R17"] = (-2.45, 0)
        offsets["D5"] = (2, 0)
        row(motor_label_y, "C26", "C27", "C28", "C33", "C34", "C35")
    return offsets


def component_reference(out: Path, board: Board, bounds: Box, fab: Path) -> None:
    """Draw the component references in the routing views' board orientation."""
    x0, y0, width, height = bounds
    extra = board.antenna_overhang_mm
    panel_height = height + 6 + extra
    svg = sheet(
        "Component reference",
        f"{board.name} · {board.revision} · Top view",
        width + 9,
        panel_height + 10,
        title_size=2.5,
    )
    svg.set("font-family", "Arial, Helvetica, sans-serif")
    # Keep the print scale and give the standalone SVG a readable screen width.
    draw(svg, "style").text = """
        @media screen {
            :root { width: min(100%, 1360px); height: auto; }
            [data-label]:hover .package { fill: #fcd34d; fill-opacity: .65; stroke: #b45309; stroke-width: .12; }
            [data-label]:hover line { stroke: #b45309; stroke-width: .18; }
            [data-label]:hover text { fill: #0f172a; paint-order: stroke; stroke: #fde68a; stroke-width: .23; }
        }
    """
    panel = plot_panel(
        svg,
        fab,
        0,
        10,
        width + 9,
        panel_height,
        f"-4.5 {-3 - extra:g} {width + 9:g} {panel_height:g}",
        "#8a97a8",
    )
    draw(panel, "rect", behind=True, width=width, height=height, fill="white")
    key_y = 9.5
    for key_x, kind, name in (
        (width - 19, "R", "Resistors"),
        (width - 6, "C", "Capacitors"),
    ):
        colour = REFERENCE_COLOURS[kind]
        text(svg, key_x, key_y, kind, size=1.65, colour=colour, font_weight="bold")
        text(svg, key_x + 2, key_y, name, size=1.35, colour=colour)
    for pad in mounting_pads(board):
        x, y = pad.xy
        draw(
            panel,
            "circle",
            cx=x - x0,
            cy=y - y0,
            r=pad.drill[0] / 2,
            fill="none",
            stroke="#8a97a8",
            stroke_width=0.13,
        )

    bodies = component_boxes(board, bounds)
    anchors = []
    parts = {}
    for fp in board.footprints:
        if "board_only" in fp.attributes and fp.pads:
            # Only the drill is visible inside the mounting hardware keepout.
            pad = fp.pads[0]
            a, b, c, d = pad.bounds(pad.drill)
            bodies[fp.ref] = a - x0, b - y0, c - x0, d - y0
        elif "board_only" not in fp.attributes and not fp.ref.startswith("TP"):
            parts[fp.ref] = fp
            a, b, c, d = bodies[fp.ref]
            anchors.append(((a + c) / 2, (b + d) / 2, fp.ref))
    place_labels(
        panel,
        anchors,
        (-4.2, -2.8, width + 8.4, height + 5.6),
        size=1.04 if width == height else 1.10,
        clearance=0.12,
        spacing=0.18,
        preferred_offsets=reference_offsets(bodies, board.name),
        captions={
            "U3": board.module or "MCU",
            board.ref_on("U", "X_A1"): "X AXIS",
            board.ref_on("U", "Y_A1"): "Y AXIS",
            "J1": "USB-C",
            board.ref_on("J", "VIN_RAW"): "12 V IN",
            "J4": "X MOTOR",
            "J5": "Y MOTOR",
        },
        artwork=list(artwork_boxes(panel)),
        footprint_boxes=bodies,
    )
    style_component_reference(panel, bodies, parts)
    save(svg, out / "component-reference.svg")


def style_component_reference(
    panel: ET.Element, bodies: Mapping[str, Box], parts: Mapping[str, Footprint]
) -> None:
    for group in panel.findall(".//*[@data-label]"):
        ref = group.attrib["data-label"]
        label_colour = REFERENCE_COLOURS.get(ref[0])
        fp = parts[ref]
        a, b, c, d = bodies[ref]
        if label_colour:
            caption = group.find(SVG + "text")
            assert caption is not None
            caption.set("fill", label_colour)
        # Keep each footprint and its caption in one hover target.
        body = draw(
            group,
            "rect",
            behind=True,
            x=a,
            y=b,
            width=c - a,
            height=d - b,
            fill=label_colour or "transparent",
            fill_opacity=0.16 if label_colour else 0,
        )
        body.set("class", "package")
        if "CP_Radial" in fp.land:
            body.set("rx", str((c - a) / 2))
        draw(group, "title").text = f"{ref} · {fp.fields['Value']}"


def mask_and_paste(
    out: Path,
    pcb: Path,
    work: Path,
    board: Board,
    bounds: Box,
    plot: Callable[[Path, str, Path], object],
) -> None:
    # Inspect the S3 ESD array and X driver at the same scale.
    detail_rows = (
        (("U2", 77), ("U8", 110))
        if board.name == "PCW-MC-S3"
        else (("U4", 77), ("U9", 110))
    )
    paste_colour = "#74479b"
    top_colour = COPPER_COLOURS["F.Cu"]
    detail_columns = (
        ("F.Paste", 80, "Paste", paste_colour),
        ("F.Mask", 113, "Mask", top_colour),
    )
    detail_pcb = work / "aperture-detail.kicad_pcb"
    board.write_aperture_view(detail_pcb, {ref for ref, _ in detail_rows})
    svg = sheet(
        "Solder mask and paste",
        "All panels use the top-view orientation · Colored areas are openings",
        158,
        141,
    )
    for layer, label, x, y, colour in (
        ("F.Mask", "Top solder mask", 4, 16, top_colour),
        ("B.Mask", "Bottom solder mask", 80, 16, COPPER_COLOURS["B.Cu"]),
        ("F.Paste", "Top paste stencil", 4, 73, paste_colour),
    ):
        path = work / f"{layer}.svg"
        plot(pcb, layer, path)
        text(svg, x, y, label, font_weight="bold")
        plot_panel(svg, path, x, y + 2, *bounds[2:], colour=colour)
    detail_plots = {layer: work / f"detail-{layer}.svg" for layer, *_ in detail_columns}
    for layer, path in detail_plots.items():
        plot(detail_pcb, layer, path)

    x0, y0, _, _ = bounds
    for ref, y in detail_rows:
        cx, cy = board.by_ref[ref].xy
        text(svg, 80, y, f"{ref} aperture detail · 7 × 6 mm", font_weight="bold")
        viewbox = f"{cx - x0 - 3.5:g} {cy - y0 - 3:g} 7 6"
        for layer, x, _, colour in detail_columns:
            plot_panel(svg, detail_plots[layer], x, y + 2, 28, 24, viewbox, colour)
    for _, x, heading, colour in detail_columns:
        text(svg, x, 72, heading, colour=colour)
    save(svg, out / "mask-and-paste.svg")


def board_bounds(edges: Iterable[tuple[Sequence[float], Sequence[float]]]) -> Box:
    xs, ys = zip(*chain.from_iterable(edges), strict=True)
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def usb_review(out: Path, board: Board, bounds: Box, fab: Path) -> None:
    pair = re.compile(r"USB_D[PM](?:_ESD|_CONN)?$")

    def usb_items(kind: str) -> list[SExpr]:
        return [
            node
            for node in children(board.tree, kind)
            if pair.fullmatch(values(node, "net", [""])[0])
        ]

    segments = usb_items("segment")
    vias = usb_items("via")
    require(not usb_items("arc"), "USB review expects straight trace segments")
    require(segments, "USB review found no differential pair")
    require(
        all(values(s, "layer")[0] in COPPER_COLOURS for s in segments),
        "USB review encountered an unknown copper layer",
    )
    pads = [
        (f.ref, p) for f in board.footprints for p in f.pads if pair.fullmatch(p.net)
    ]
    usb_refs = {ref for ref, _ in pads}
    s3 = board.name == "PCW-MC-S3"
    connector_y = board.by_ref["J1"].xy[1]
    anchors = []
    for footprint in board.footprints:
        if footprint.ref in usb_refs:
            xy = footprint.xy
            if footprint.fields.get("MPN") == "TPD4E05U06DQAR":
                # Keep the ESD callout above the pair.
                xy = min(
                    (p.xy for p in footprint.pads if p.number in {"1", "2"}),
                    key=lambda point: point[1],
                )
            elif board.name in {"PCW-MC-C3", "PCW-MC-S3"} and footprint.ref == "U3":
                # Anchor just inside the shield beside the two USB pads.
                dm, dp = (p for ref, p in pads if ref == "U3")
                x1, _, x2, _ = dm.bounds(dm.size)
                xy = (x2 + 0.3 if s3 else x1 - 0.3), (dm.xy[1] + dp.xy[1]) / 2
            anchors.append((*xy, footprint.ref))
    coords = (
        [values(s, k) for s in segments for k in ("start", "end")]
        + [p.xy for _, p in pads]
        + [values(v, "at") for v in vias]
        + [(x, y) for x, y, _ in anchors]
    )
    xs, ys = zip(*coords, strict=True)
    left, top = min(xs) - 1.6, min(ys) - 1.6
    width, height = max(xs) - left + 1.6, max(ys) - top + 1.6
    pw = 68
    ph = pw * height / width
    svg = sheet(
        "USB differential pair", "Top view · L1 red · L4 teal", pw + 8, ph + 17.5
    )
    panel = draw(
        svg,
        "svg",
        x=4,
        y=13.5,
        width=pw,
        height=ph,
        viewBox=f"{left} {top} {width} {height}",
    )
    x0, y0, _, _ = bounds
    backdrop = draw(panel, "g", transform=f"translate({x0} {y0})", opacity=".22")
    append_artwork(backdrop, ET.parse(fab).getroot())
    trace_boxes: list[tuple[str, Box]] = []
    for node in segments:
        x1, y1 = values(node, "start")
        x2, y2 = values(node, "end")
        (layer,) = values(node, "layer")
        line = draw(
            panel,
            "line",
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stroke=COPPER_COLOURS[layer],
            stroke_width=values(node, "width")[0],
            stroke_linecap="round",
        )
        (net,) = values(node, "net")
        draw(line, "title").text = f"{net} · {layer}"
        trace_boxes.extend((net, box) for box in artwork_boxes((line,)))
    for node in vias:
        x, y = values(node, "at")
        draw(
            panel,
            "circle",
            cx=x,
            cy=y,
            r=values(node, "size")[0] / 2,
            fill=PAPER,
            stroke=TEXT,
            stroke_width=0.08,
        )
    contacts = list(artwork_boxes(panel.findall(SVG + "circle")))
    pin_nets = {}
    for ref, pad in pads:
        x, y = pad.xy
        w, h = pad.size
        layer = "F.Cu" if pad.on_layer("F.Cu") else "B.Cu"
        require(
            pad.shape in {"rect", "roundrect", "circle", "oval"},
            f"USB review cannot plot {ref}.{pad.number} pad shape {pad.shape}",
        )
        pad_rect = draw(
            panel,
            "rect",
            x=x - w / 2,
            y=y - h / 2,
            width=w,
            height=h,
            rx=pad.radius,
            fill=COPPER_COLOURS[layer],
            transform=f"rotate({-pad.angle:g} {x} {y})",
        )
        draw(pad_rect, "title").text = f"{ref}.{pad.number} · {pad.net}"
        contacts.append(pad.bounds(pad.size, margin=0.09))
        if ref == "J1" and pad.number in {"B6", "B7"}:
            # Label the outer contacts of the four-pin row.
            _, pad_top, _, pad_bottom = pad.bounds(pad.size)
            pin_y = pad_top if y < connector_y else pad_bottom
            label = "D+" if pad.net.startswith("USB_DP") else "D−"
            anchors.append((x, pin_y, label))
            pin_nets[label] = pad.net
    fabrication_boxes = [
        (a + x0, b + y0, c + x0, d + y0) for a, b, c, d in artwork_boxes(backdrop)
    ]
    leader_regions = {
        label: (
            *contacts,
            *(box for net, box in trace_boxes if net != pin_nets.get(label)),
        )
        for _, _, label in anchors
    }
    place_labels(
        panel,
        anchors,
        (left, top, width, height),
        size=0.44,
        clearance=0.12,
        spacing=0.08,
        artwork=(*fabrication_boxes, *contacts, *(box for _, box in trace_boxes)),
        leader_obstacles=leader_regions,
        preferred_offsets={"R9": (0, -1.1), "R10": (0, 1.1), "U3": (0.8, 0)}
        if s3
        else None,
    )
    save(svg, out / "usb-routing.svg")


def probe_map(out: Path, csv_path: Path, bounds: Box, fab: Path, board: Board) -> None:
    x0, y0, w, h = bounds
    by_side = defaultdict(list)
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_side[row["Side"]].append(row)
    sides = [side for side in ("Top", "Bottom") if side in by_side]
    svg = sheet(
        "Probe locations",
        "Board sides as viewed from above and below"
        if len(sides) == 2
        else f"All test points on the {sides[0].lower()} side",
        (w + 8) * len(sides),
        h + 48,
    )
    mounting_holes = list(mounting_pads(board))
    for index, side in enumerate(sides):
        x = 4 + index * (w + 8)
        text(svg, x, 15, side, font_weight="bold")
        draw(
            svg,
            "rect",
            x=x,
            y=17,
            width=w,
            height=h,
            fill="#eef2f6",
            stroke="#64748b",
            stroke_width=0.12,
        )
        panel = draw(svg, "svg", x=x, y=17, width=w, height=h, viewBox=f"0 0 {w} {h}")
        outlines: list[Box] = []
        if side == "Top":
            group = draw(panel, "g", opacity=0.18)
            append_artwork(group, ET.parse(fab).getroot())
            outlines.extend(artwork_boxes(group))
        for pad in mounting_holes:
            px, py = pad.xy
            cx = px - x0 if side == "Top" else w - (px - x0)
            draw(
                panel,
                "circle",
                cx=cx,
                cy=py - y0,
                r=min(pad.drill) / 2,
                fill=PAPER,
                stroke="#94a3b8",
                stroke_width=0.13,
            )
        anchors = []
        for i, row in enumerate(by_side[side]):
            px = float(row["CAD_X_mm"]) - x0
            py = float(row["CAD_Y_down_mm"]) - y0
            if side == "Bottom":
                px = w - px
            anchors.append((px, py, row["Reference"]))
            text(
                svg,
                x + (i // 7) * min(33, w / 2),
                h + 21 + (i % 7) * 3,
                f"{row['Reference']}  {row['Net']}",
                size=1.45,
            )
        outlines.extend(artwork_boxes(panel))
        place_labels(
            panel,
            anchors,
            (0, 0, w, h),
            size=0.98,
            clearance=0.36,
            spacing=0.12,
            artwork=outlines,
        )
        for px, py, _ in anchors:
            draw(
                panel,
                "circle",
                cx=px,
                cy=py,
                r=0.32,
                fill="#a23443",
                stroke="#fff",
                stroke_width=0.1,
            )
    save(svg, out / "probe-map.svg")
