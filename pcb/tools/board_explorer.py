"""Refresh the inline KiCad artwork and component index in the standalone HTML."""

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from html import escape
from itertools import chain
from pathlib import Path
from xml.etree import ElementTree as ET

from pcb.tools import routing_zh
from pcb.tools.board_data import CappedDrill, ref_key
from pcb.tools.board_routes import board_routes, pad_id, trace_connections
from pcb.tools.inspection_views import (
    SVG,
    Box,
    Line,
    board_bounds,
    board_edges,
    draw,
    stroke_boxes,
)
from pcb.tools.kicad_board import (
    Board,
    Footprint,
    Pad,
    Point,
    SExpr,
    children,
    fabrication_shapes,
    read_kicad,
    rotate,
    values,
)
from pcb.tools.route_flow import route_flows
from pcb.tools.routing_labels import LABEL_BASELINE, area, bounds, routing_labels

UI = Path(__file__).resolve().parent / "explorer"
COMPONENT_KINDS = ("Resistor", "Capacitor", "LED")
BOM_PRIORITY = {
    prefix: rank
    for rank, prefix in enumerate(("U", "Q", "J", "L", "D", "SW", "F", "Y", "R", "C"))
}
VIA_RAILS = {"V3V3": "3.3 V", "V12": "12 V"}


def fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".") or "0"


def coords(point: Iterable[float]) -> str:
    return " ".join(map(fmt, point))


def rect(
    parent: ET.Element, x: float, y: float, w: float, h: float, **attrs: object
) -> ET.Element:
    return draw(
        parent, "rect", x=fmt(x), y=fmt(y), width=fmt(w), height=fmt(h), **attrs
    )


def pad_rect(
    parent: ET.Element, pad: Pad, size: Point, radius: float, **attrs: object
) -> ET.Element:
    w, h = size
    return rect(
        parent,
        -w / 2,
        -h / 2,
        w,
        h,
        rx=fmt(radius),
        transform=f"translate({coords(pad.xy)}) rotate({fmt(-pad.angle)})",
        **attrs,
    )


def fab_line_contours(lines: Iterable[Line]) -> Iterator[list[Point]]:
    """Walk the faces of a fabrication outline, even when strokes meet at a corner."""
    neighbors = defaultdict(set)
    for a, b in lines:
        neighbors[a].add(b)
        neighbors[b].add(a)
    around = {
        p: sorted(adjacent, key=lambda q: math.atan2(q[1] - p[1], q[0] - p[0]))
        for p, adjacent in neighbors.items()
    }
    visited = set()
    for start, adjacent in around.items():
        for end in adjacent:
            if (start, end) in visited:
                continue
            a, b = start, end
            contour = []
            while (a, b) not in visited:
                visited.add((a, b))
                contour.append(a)
                turns = around[b]
                a, b = b, turns[turns.index(a) - 1]
            yield contour


def contour_area(points: Sequence[Sequence[float]]) -> float:
    edges = zip(points, chain(points[1:], points[:1]), strict=True)
    return abs(sum(x * v - y * u for (x, y), (u, v) in edges)) / 2


def draw_component_center(group: ET.Element, fp: Footprint, family: str) -> None:
    if family not in COMPONENT_KINDS or len(fp.pads) != 2:
        return
    first, second = fp.pads
    # These packages place their leads along local X. Inset the colour from
    # the side edges and let the copper lands drawn above it define both ends.
    draw(
        group,
        "path",
        d=f"M{coords(first.xy)}L{coords(second.xy)}",
        stroke_width=fmt(0.8 * min(first.size[1], second.size[1])),
        data_kind=family.lower(),
        **{"class": "component-center"},
    )


def package_art(
    node: SExpr,
    fp: Footprint,
    group: ET.Element,
    fills: ET.Element,
    component: str | None,
) -> list[Box]:
    """Use actual fabrication outlines, including rotated, off-centre connectors."""
    side = fp.layer[0]
    art = draw(
        group,
        "g",
        **{"class": "body-art"},
        transform=f"translate({coords(fp.xy)}) rotate({fmt(-fp.angle)})",
    )
    strokes: list[Box] = []
    lines: list[Line] = []
    contours: list[Sequence[Sequence[float]]] = []
    for item, points in fabrication_shapes(node, side + ".Fab"):
        kind = str(item[0])
        if kind == "fp_line":
            a, b = points
            draw(art, "path", d=f"M{coords(a)}L{coords(b)}")
            (ax, ay), (bx, by) = a, b
            lines.append(((ax, ay), (bx, by)))
        elif kind == "fp_rect":
            a, b = points[0], points[2]
            rect(
                art,
                min(a[0], b[0]),
                min(a[1], b[1]),
                abs(b[0] - a[0]),
                abs(b[1] - a[1]),
            )
        elif kind == "fp_poly":
            draw(art, "polygon", points=" ".join(coords(p) for p in points[:-1]))
        elif kind == "fp_circle":
            x, y = values(item, "center")
            r = math.dist((x, y), values(item, "end"))
            draw(art, "circle", cx=fmt(x), cy=fmt(y), r=fmt(r))

        if kind != "fp_line":
            contours.append(points)
        corners = (rotate(x, y, fp.angle) for x, y in points)
        board_points = ((fp.xy[0] + u, fp.xy[1] + v) for u, v in corners)
        strokes.extend(stroke_boxes(board_points, 0.14))
    if component is None:
        return strokes

    fill = draw(fills, "g", id=f"fill-{fp.ref}")
    draw_component_center(fill, fp, component)
    # Internal markings, screw heads and polarity symbols are smaller than the housing.
    contours.extend(fab_line_contours(lines))
    body = max(contours, key=contour_area, default=None)
    if body and contour_area(body) > 1e-6:
        draw(
            fill,
            "polygon",
            **{"class": "package-body"},
            transform=art.get("transform"),
            points=" ".join(coords(p) for p in body),
        )
    return strokes


def footprint_pads(
    group: ET.Element, pads: Sequence[Pad], capped_drills: AbstractSet[CappedDrill]
) -> list[Box]:
    """Draw copper lands with their drill features on top."""
    boxes = []
    copper = [
        (i, p) for i, p in enumerate(pads) if p.on_layer("F.Cu") or p.on_layer("B.Cu")
    ]
    # Viewed from the top, the exposed pad covers the smaller same-net lands inside it.
    for i, pad in sorted(
        copper, key=lambda item: (item[1].on_layer("F.Cu"), math.prod(item[1].size))
    ):
        pad_rect(
            group,
            pad,
            pad.size,
            pad.radius,
            data_net=pad.net,
            data_pin=pad.number,
            id=pad_id(group.get("data-ref"), i),
            **{"class": "land"},
        )
        boxes.append(pad.bounds(pad.size, margin=0.10))
    for pad in pads:
        diameter, height = pad.drill
        if not diameter:
            continue
        if diameter == height and (*pad.xy, diameter) in capped_drills:
            x, y = pad.xy
            draw(
                group,
                "circle",
                cx=fmt(x),
                cy=fmt(y),
                r=fmt(diameter / 2),
                **{"class": "thermal-cap"},
            )
        else:
            pad_rect(group, pad, pad.drill, min(pad.drill) / 2, **{"class": "hole"})
        boxes.append(pad.bounds(pad.drill, margin=0.10))
    return boxes


def routing_art(
    board: Board, parts: Mapping[str, str], capped_drills: AbstractSet[CappedDrill]
) -> ET.Element:
    edges = board_edges(board)
    x, y, w, h = board_bounds(edges)
    art = ET.Element(
        SVG + "svg",
        {
            "class": "board",
            "role": "group",
            "aria-label": "Component-side view of top and bottom copper. Select a via or a trace to highlight its connections.",
        },
    )
    rect(art, x, y, w, h, **{"class": "substrate"})
    # Both the component colours and the selected package fill sit under the copper.
    fills = draw(art, "g", aria_hidden="true", **{"class": "component-fills"})
    artwork = [box for edge in edges for box in stroke_boxes(edge, 0.10)]
    if children(board.tree, "arc"):
        raise ValueError("Routed arcs need a matching SVG arc.")
    routes, markers = board_routes(board)
    connections = trace_connections(board, routes)
    flows = route_flows(board, routes, connections)
    branch_refs: dict[int, set[str]] = defaultdict(set)
    for i, route in enumerate(routes):
        connection = connections[i]
        flow = flows[i]
        branch_refs[connection].update(
            end.removeprefix("pad-").rsplit("-", 1)[0]
            for end in route.ends
            if end.startswith("pad-")
        )
        side = "top" if route.layer == "F.Cu" else "bottom"
        group = draw(
            art,
            "g",
            data_net=route.net,
            data_connection=connection,
            data_ends=" ".join(
                reversed(route.ends)
                if flow.reverse and route.net == "TMC_BUS"
                else route.ends
            ),
            data_offset=fmt(flow.offset),
            **({"role": "button", "tabindex": "0"} if i == connection else {}),
            **{"class": "trace " + side},
        )
        segments = reversed(route.segments) if flow.reverse else iter(route.segments)
        for start, end, width in segments:
            if flow.reverse:
                start, end = end, start
            draw(
                group,
                "line",
                x1=fmt(start[0]),
                y1=fmt(start[1]),
                x2=fmt(end[0]),
                y2=fmt(end[1]),
                stroke_width=fmt(width),
            )
            artwork.extend(stroke_boxes([start, end], width / 2 + 0.10))
    for marker, ((cx, cy), name) in markers.items():
        draw(
            art,
            "circle",
            id=marker,
            cx=fmt(cx),
            cy=fmt(cy),
            r=".15",
            data_name=name,
            **{"class": "route-node"},
        )
    physical_contacts = []
    for i, via in enumerate(children(board.tree, "via")):
        cx, cy = values(via, "at")
        net = values(via, "net")[0]
        radius = values(via, "size")[0] / 2
        clearance = radius + 0.10
        via_box = cx - clearance, cy - clearance, cx + clearance, cy + clearance
        artwork.append(via_box)
        physical_contacts.append(via_box)
        draw(
            art,
            "circle",
            cx=cx,
            cy=cy,
            r=fmt(radius),
            data_net=net,
            aria_label=f"{VIA_RAILS.get(net, net)} via",
            role="button",
            tabindex="0",
            id=f"via-{i}",
            **{"class": "via"},
        )
        draw(
            art,
            "circle",
            cx=cx,
            cy=cy,
            r=fmt(values(via, "drill")[0] / 2),
            **{"class": "hole"},
        )
    anchors, bodies, footprints, hits = {}, {}, {}, {}
    for node, fp in board.footprint_items():
        g = ET.Element(SVG + "g", {"data-ref": fp.ref, "class": "footprint"})
        component = parts.get(fp.ref)
        strokes = package_art(node, fp, g, fills, component)
        artwork.extend(strokes)
        lands = footprint_pads(g, fp.pads, capped_drills)
        artwork.extend(lands)
        physical_contacts.extend(lands)
        if strokes or lands:
            bodies[fp.ref] = bounds(strokes or lands)
        # Test points have selectable copper but no package or BOM entry.
        if component is None and not fp.ref.startswith("TP"):
            art.append(g)
            continue
        footprints[fp.ref] = g
        anchors[fp.ref] = fp.xy
        hits[fp.ref] = bounds([bodies[fp.ref], *lands])

    positions = routing_labels(
        anchors,
        bodies,
        hits,
        artwork,
        physical_contacts,
        (x - 3, y - 3, x + w + 3, y + h + 3),
        branch_refs.values(),
        board=board,
    )
    captions = ET.Element(SVG + "g", {"aria-hidden": "true"})
    # Draw smaller hit areas last when neighbours share a touch margin.
    for ref in sorted(hits, key=lambda k: area(hits[k]), reverse=True):
        g = footprints[ref]
        art.append(g)
        a, b, c, d = hits[ref]
        hit = draw(
            g,
            "a",
            id=ref,
            href=f"#{ref}",
            aria_label=f"{ref}, {parts.get(ref, 'Test point')}",
            **{"class": "part-hit"},
        )
        width, height = max(c - a, 1.9), max(d - b, 1.9)
        rect(hit, (a + c - width) / 2, (b + d - height) / 2, width, height)
        caption = draw(
            captions, "g", id=f"caption-{ref}", data_ref=ref, **{"class": "caption"}
        )
        for label, (a, b, c, _) in positions[ref]:
            draw(
                caption,
                "text",
                x=fmt((a + c) / 2),
                y=fmt(b + LABEL_BASELINE),
                **{"class": "ref-label" if label == ref else "board-name"},
            ).text = label
    # Mark the controller pins only while the shared driver UART is selected.
    controller = board.by_ref["U3"]
    uart = [p for p in controller.pads if p.net in {"TMC_TX", "TMC_BUS"}]
    same_row = len({p.xy[1] for p in uart}) == 1
    # The two S3 pins are both right of the module center. Spread their
    # labels outward from the pair and leave room for the longer module pads.
    right = max(uart, key=lambda p: p.xy[0]) if same_row else None
    for pad in uart:
        px, py = pad.xy
        draw(
            captions,
            "text",
            x=fmt(px if same_row else px - 3.1),
            y=fmt(pad.bounds(pad.size)[1] - 0.7 if same_row else py),
            text_anchor="start" if pad is right else "end",
            **{"class": "uart-pin ref-label"},
        ).text = "TX" if pad.net == "TMC_TX" else "RX"
    art.append(captions)
    label_boxes = [box for labels in positions.values() for _, box in labels]
    a, b, c, d = bounds([(x, y, x + w, y + h), *hits.values(), *label_boxes])
    # Give both rulers the same clearance from the PCB, including any overhang.
    inset = max(x - a, y - b) + 0.8
    left, top = x - inset, y - inset
    art.set("viewBox", coords((left, top, c + 0.8 - left, d + 0.8 - top)))
    return art


def routing_ruler(
    axis: str,
    origin: float,
    length: float,
    view_origin: float,
    view_length: float,
    *,
    zh: bool = False,
) -> str:
    """Align ticks to the board viewBox, with tick heights and labels in CSS pixels."""
    along, across = ("x", "y") if axis == "x" else ("y", "x")
    svg = ET.Element(
        SVG + "svg",
        {
            "class": f"ruler ruler-{axis}",
            "role": "img",
            "aria-label": f"{axis.upper()} 轴标尺，0 至 {fmt(length)} 毫米"
            if zh
            else f"{axis.upper()} ruler, 0 to {fmt(length)} millimetres",
        },
    )

    def position(mm: float) -> str:
        return f"{fmt(100 * (origin + mm - view_origin) / view_length)}%"

    # The baseline faces the board. Longer ticks mark each 5 mm and 10 mm.
    baseline = 30
    # Match the outer ink edges of the top digits and the right-aligned side labels.
    label_position = 15 if axis == "x" else 19
    draw(
        svg,
        "line",
        **{
            along + "1": position(0),
            along + "2": position(length),
            across + "1": baseline,
            across + "2": baseline,
        },
    )
    for mm in [*range(math.ceil(length)), length]:
        endpoint = mm == 0 or mm == length
        major = endpoint or mm % 10 == 0
        tick = 9 if major else 6 if mm % 5 == 0 else 3
        offset = position(mm)
        draw(
            svg,
            "line",
            **{
                along + "1": offset,
                along + "2": offset,
                across + "1": baseline - tick,
                across + "2": baseline,
            },
        )
        # Keep the exact edge dimension legible if it falls near a numbered tick.
        if endpoint or (major and length - mm >= 6):
            draw(svg, "text", **{along: offset, across: label_position}).text = fmt(mm)
    return ET.tostring(svg, encoding="unicode")


def schematic_html(schematic: Path, folder: Path, parts: Mapping[str, str]) -> str:
    sheets = {}
    for path in folder.glob("*.svg"):
        art = ET.parse(path).getroot()
        labels = [node.text or "" for node in art.iter(SVG + "text")]
        page = int(next(s for s in labels if s.startswith("Id: "))[4:].split("/")[0])
        sheet_path = next(s for s in labels if s.startswith("Sheet: "))
        name = sheet_path.removeprefix("Sheet: ").strip("/") or "System overview"
        # An SVG title becomes a tooltip over the entire drawing.
        if (title := art.find(SVG + "title")) is not None:
            art.remove(title)
        sheets[page] = name, art

        # KiCad draws each label twice: searchable text followed by its visible glyphs.
        for group in art.iter(SVG + "g"):
            for i, node in enumerate(group):
                if node.tag != SVG + "text" or node.text not in parts:
                    continue
                ref = node.text
                link = ET.Element(
                    SVG + "a",
                    {
                        "href": f"pcb-routing.en.html#{ref}",
                        "aria-label": f"{ref} on PCB",
                    },
                )
                end = i + 1
                if end < len(group) and group[end].get("class") == "stroked-text":
                    end += 1
                link.extend(group[i:end])
                group[i:end] = [link]

    root = read_kicad(schematic)
    _, overview = sheets[1]
    for sheet in children(root, "sheet"):
        instances = children(sheet, "instances")[0]
        project_node = children(instances, "project")[0]
        page = int(values(children(project_node, "path")[0], "page")[0])
        name, _ = sheets[page]
        jump = draw(overview, "a", href=f"#sheet-{page}", aria_label=name)
        rect(
            jump,
            *values(sheet, "at"),
            *values(sheet, "size"),
            fill="transparent",
            stroke="none",
        )

    close = '<button class="close-sheet" type="button" aria-label="Exit full screen">×</button>'
    return close + "\n".join(
        f'<section class="sheet" id="sheet-{page}" tabindex="-1" aria-label="{escape(name)}">'
        '<button type="button" class="open-sheet" hidden '
        f'title="Full screen" aria-label="Full screen: {escape(name)}"></button>'
        f"{ET.tostring(art, encoding='unicode')}</section>"
        for page, (name, art) in sorted(sheets.items())
    )


def bom_sort_key(row: Mapping[str, str]) -> tuple[int, str, int]:
    prefix, number = ref_key(row["Designators"].partition(",")[0])
    return BOM_PRIORITY.get(prefix, len(BOM_PRIORITY)), prefix, number


def bom_html(
    rows: Sequence[Mapping[str, str]], fitted_count: int, *, zh: bool = False
) -> str:
    if zh:
        headings = ("元器件", "位号", "数量", "型号与封装", "嘉立创")
        summary = f"共 {fitted_count} 个元器件 · {len(rows)} 种物料"
        part_url = "https://www.jlc-smt.com/lcsc/detail/{code}.html"
    else:
        headings = (
            "Component",
            "References",
            "Qty",
            "Part number and package",
            "JLCPCB",
        )
        summary = f"{fitted_count} fitted components · {len(rows)} distinct parts"
        part_url = "https://jlcpcb.com/partdetail/{code}"
    _, references, qty, _, supplier = headings
    part_number = "型号" if zh else "Part number"
    through_hole = "插件" if zh else "Through-hole"
    body = []
    for row in rows:
        refs = row["Designators"].split(",")
        code = escape(row["LCSC"])
        links = ", ".join(
            f'<a id="bom-{ref}" href="#{ref}">{ref}</a>' for ref in map(escape, refs)
        )
        component = row["Component"]
        spec = row["Specification"]
        process = row["Process"]
        package = row["Package"].replace("Plugin", through_hole)
        if zh:
            component = routing_zh.component(component, row["MPN"])
            spec = routing_zh.specification(spec)
            process = routing_zh.PROCESSES.get(process, process)
        package = ", ".join(field.strip() for field in package.split(","))
        body.append(
            f'<tr><th scope="row" class="component">{escape(component)}'
            f'<span class="part-detail">{escape(spec)}</span></th>'
            f'<td class="refs" data-label="{references}">{links}</td>'
            f'<td class="qty" data-label="{qty}">{int(row["Quantity"])}</td>'
            f'<td class="mpn" data-label="{part_number}">'
            f'<span class="part-number">{escape(row["MPN"])}</span>'
            f'<span class="part-detail">{escape(package)} · {escape(process)}</span></td>'
            f'<td class="source" data-label="{supplier}"><span class="part-number">'
            f'<a href="{part_url.format(code=code)}">{code}</a></span></td></tr>'
        )
    return (
        '<section class="bom" id="parts" aria-labelledby="bom-title">'
        f'<h2 id="bom-title">{"物料清单" if zh else "Bill of materials"}</h2>'
        f'<p class="metadata">{summary}</p>'
        '<table id="bom-table" aria-labelledby="bom-title"><thead><tr>'
        + "".join(f'<th scope="col">{heading}</th>' for heading in headings)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></section>"
    )


def routing_script(board: Board) -> str:
    """Connect the shared viewer to the regulator's input land on this board."""
    buck = board.ref_on("U", "BUCK_SW")
    (vin,) = (p.number for p in board.by_ref[buck].pads if p.net == "V12")
    if not (buck[1:].isdecimal() and vin.isdecimal()):
        raise ValueError(f"Invalid regulator reference or input pad: {buck}.{vin}")
    return (
        (UI / "routing.js")
        .read_text(encoding="utf-8")
        .replace("@BUCK_REF@", buck)
        .replace("@VIN_PIN@", vin)
    )


def write_board_pages(
    output: Path,
    board: Board,
    schematic: Path,
    plots: Path,
    capped_drills: AbstractSet[CappedDrill],
) -> None:
    ET.register_namespace("", SVG[1:-1])
    with (output / "assembly/purchase.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = sorted(csv.DictReader(stream), key=bom_sort_key)
    parts, zh_parts = {}, {}
    for row in rows:
        name = row["Component"]
        translated = routing_zh.component(name, row["MPN"])
        for ref in row["Designators"].split(","):
            parts[ref] = name
            zh_parts[ref] = translated
    template = (UI / "page.html").read_text(encoding="utf-8")
    board_name = escape(board.name)
    revision = escape(board.revision.removeprefix("v"))
    css = (UI / "explorer.css").read_text(encoding="utf-8")
    fullscreen = (UI / "fullscreen.js").read_text(encoding="utf-8")

    def write_page(
        view: str,
        title: str,
        content: str,
        script: str,
        *,
        extra_css: str = "",
        zh: bool = False,
    ) -> None:
        html = template.format(
            lang="zh-CN" if zh else "en",
            docs="文档" if zh else "Docs",
            view=view,
            title=title,
            css=css + extra_css,
            content=content,
            script=f"<script>{fullscreen}\n{script}</script>",
        )
        suffix = (".zh" if zh else ".en") if view == "pcb-routing" else ""
        (output / f"{view}{suffix}.html").write_text(
            html, encoding="utf-8", newline="\n"
        )

    write_page(
        "schematic",
        "Motion controller schematic",
        schematic_html(schematic, plots, parts),
        (UI / "schematic.js").read_text(encoding="utf-8"),
        extra_css="\n" + (UI / "schematic.css").read_text(encoding="utf-8"),
    )

    x, y, width, height = board_bounds(board_edges(board))
    art = routing_art(board, parts, capped_drills)
    vx, vy, vw, vh = map(float, art.attrib["viewBox"].split())
    rail_keys = "".join(
        f'<span><i class="via-key" data-net="{net}"></i>{voltage}</span>'
        for net, voltage in VIA_RAILS.items()
    )
    script = routing_script(board)
    for zh in (False, True):
        title = "PCB 布线图" if zh else "PCB routing"
        board_label = f"{board_name} · {'版本' if zh else 'Rev'} {revision}"
        if zh:
            # Reuse the English page's geometry, including the expensive label layout.
            art.set(
                "aria-label",
                "顶层俯视图，顶层与底层走线叠加显示。选择过孔或走线可高亮显示其连接。",
            )
            for via in art.findall('.//*[@class="via"]'):
                net = via.attrib["data-net"]
                via.set("aria-label", f"{VIA_RAILS.get(net, net)} 过孔")
            for hit in art.findall('.//*[@class="part-hit"]'):
                ref = hit.attrib["id"]
                name = zh_parts.get(ref, routing_zh.COMPONENTS["Test point"])
                hit.set("aria-label", f"{ref}，{name}")
        component_keys = "".join(
            f'<span><i class="chip-key" data-kind="{kind.lower()}"></i>{routing_zh.COMPONENTS[kind] if zh else kind}</span>'
            for kind in COMPONENT_KINDS
        )
        write_page(
            "pcb-routing",
            title,
            f"""<div class="routing-intro"><h1>{title}</h1>
<p class="board-meta"><span>{board_label}</span><span>{width:g} × {height:g} mm</span><a href="#parts">{"物料清单" if zh else "Bill of materials"} <span aria-hidden="true">↓</span></a></p></div>
<figure class="routing-figure" aria-labelledby="board-view">
<figcaption><strong id="board-view">{"顶层俯视图" if zh else "Component-side view"}</strong>
<span class="legend">
  <span class="legend-group">{component_keys}</span>
  <span class="legend-group">
    <span><i class="top-key"></i>{"顶层铜箔" if zh else "Top copper"}</span>
    <span><i class="bottom-key"></i>{"底层铜箔" if zh else "Bottom copper"}</span>
  </span>
  <span class="legend-group">
    <b>{"过孔" if zh else "Vias"}</b>{rail_keys}
    <span><i class="via-key"></i>{"地 / 信号" if zh else "GND / Signal"}</span>
  </span>
</span>
<button type="button" class="fullscreen-toggle" hidden>{"全屏" if zh else "Full screen"}</button>
</figcaption>
<div class="drawing-frame" style="--board-ratio:{vw / vh}">
<div class="drawing"><span class="ruler-unit" aria-hidden="true">mm</span>
{routing_ruler("x", x, width, vx, vw, zh=zh)}
{routing_ruler("y", y, height, vy, vh, zh=zh)}
{ET.tostring(art, encoding="unicode")}</div></div></figure>
{bom_html(rows, len(parts), zh=zh)}""",
            script,
            zh=zh,
        )
