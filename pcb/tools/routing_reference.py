"""Component-side routing map with both copper layers and assembly references."""

from math import prod
from pathlib import Path
from xml.etree import ElementTree as ET

from pcb.tools.board_data import THERMAL_DRILL_MM, fitted_parts
from pcb.tools.board_explorer import coords, package_art, pad_rect, rect
from pcb.tools.board_routes import surface_supplies
from pcb.tools.inspection_views import SVG, board_bounds, board_edges, draw, save, text
from pcb.tools.kicad_board import Board, Footprint, Point, children, point_value, values

INK = "#102E48"
GRAY = "#506B82"
RULE = "#BECFDD"
COLOURS = {
    "12 V": "#BC3A4B",
    "3.3 V": "#13734F",
    "Buck": "#C57811",
    "USB": "#145ACA",
    "Logic": "#7140A4",
    "X motor": "#00837C",
    "Y motor": "#CC510B",
    "UART": "#9C6D00",
    "Solenoid": "#B42972",
    "GND": "#6D829B",
}


def colour(net: str) -> str:
    if not net or net.startswith("unconnected"):
        return "#C3CFDD"
    if net in ("VIN_RAW", "VIN_FUSED", "V12", "REV_GATE"):
        return COLOURS["12 V"]
    if net in ("V3V3", "VDD_SPI", "VDD_RF"):
        return COLOURS["3.3 V"]
    if net.endswith("-FB)") or net.startswith("BUCK_"):
        return COLOURS["Buck"]
    if net.startswith(("USB_", "VBUS")):
        return COLOURS["USB"]
    if net.startswith(("ESP_TX", "ESP_RX", "TMC_")):
        return COLOURS["UART"]
    if net.startswith(("X_", "Y_")):
        return COLOURS[net[0] + " motor"]
    if net.startswith("SOL_"):
        return COLOURS["Solenoid"]
    return COLOURS["GND" if net == "GND" else "Logic"]


def line(
    g: ET.Element, a: Point, b: Point, stroke: str, width: float, **attrs: object
) -> ET.Element:
    return draw(
        g,
        "line",
        x1=a[0],
        y1=a[1],
        x2=b[0],
        y2=b[1],
        stroke=stroke,
        stroke_width=width,
        stroke_linecap="round",
        **attrs,
    )


def antenna_margin(board: Board) -> int:
    return round(board.antenna_overhang_mm * 36)


def frame(board: Board, width: float, height: float, usb_left: bool) -> ET.Element:
    # Preserve a common scale for all boards, with room for connector overhang.
    w, h = 144 + width * 36, 416 + height * 36 + antenna_margin(board)
    svg = ET.Element(
        SVG + "svg",
        {
            "width": f"{w:g}",
            "height": f"{h:g}",
            "viewBox": f"0 0 {w:g} {h:g}",
            "font-family": "Helvetica Neue, Arial, Liberation Sans, DejaVu Sans, sans-serif",
        },
    )
    draw(svg, "title").text = f"{board.name} / Routing and component references"
    rect(svg, 0, 0, w, h, fill="white")

    def caption(
        x: float,
        y: float,
        value: str,
        size: float = 31,
        fill: str = INK,
        anchor: str = "start",
        weight: int = 600,
    ) -> None:
        text(
            svg,
            x,
            y,
            value,
            colour=fill,
            size=size,
            font_weight=weight,
            text_anchor=anchor,
        )

    compact = width < 60
    caption(68, 64, board.name, 46, weight=700)
    line(svg, (400, 27), (400, 69), RULE, 2.3)
    caption(
        436, 64, "Routing and component references", 34 if compact else 42, weight=600
    )
    caption(
        w - 68,
        61,
        f"{width:g} × {height:g} mm   /   Component-side view   /   Rev {board.revision.removeprefix('v')}",
        25 if compact else 29,
        GRAY,
        "end",
        500,
    )
    line(svg, (68, 95), (w - 68, 95), RULE, 2)
    for offset, (label, c) in zip(
        (0, 190, 382, 582, 751, 944, 1190, 1438, 1638, 1937),
        COLOURS.items(),
        strict=True,
    ):
        x = 68 + offset * (w - 136) / 2168
        line(svg, (x, 139), (x + 42, 139), c, 12)
        caption(x + 60, 150, label, 25 if compact else 30)
    line(svg, (68, h - 167), (w - 68, h - 167), RULE, 2)
    for x, label in ((76, "L1  Top"), (304, "L4  Bottom")):
        line(svg, (x, h - 108), (x + 73, h - 108), INK, 8)
        if x == 304:
            line(
                svg,
                (x, h - 108),
                (x + 73, h - 108),
                "white",
                3,
                stroke_dasharray="11 10",
            )
        caption(x + 96, h - 98, label)
    draw(
        svg,
        "circle",
        cx=650,
        cy=h - 108,
        r=12,
        stroke=INK,
        stroke_width=7,
        fill="white",
    )
    caption(682, h - 98, "Via")
    parts = board.footprints
    probes = sum(f.ref.startswith("TP") for f in parts)
    holes = sum(f.ref.startswith("H") for f in parts)
    capped = sum(p.drill[0] == THERMAL_DRILL_MM for f in parts for p in f.pads)
    caption(
        w - 68,
        h - 98,
        f"{len(fitted_parts(board))} components   /   {probes} test pads   /   "
        f"{holes} mounting holes   /   {len(board.vias)} vias + {capped} capped",
        27 if compact else 31,
        INK,
        "end",
    )
    note = "Ground pours and inner planes are hidden."
    if board.name == "PCW-MC-C3":
        note = "U3 GPIO   /   X STEP 10, DIR 1   /   Y STEP 7, DIR 5   /   TX 4, RX 6   /   ARM 0, DIS 2, SOL 3"
    elif board.name == "PCW-MC-R5":
        note = "U3 GPIO   /   X STEP 0, DIR 4   /   Y STEP 10, DIR 5   /   TX 7, RX 6   /   ARM 1, DIS 2, SOL 3"
    caption(72, h - 42, note, 25 if compact else 27, GRAY, weight=500)
    caption(
        w - 68,
        h - 42,
        ("USB on the left" if usb_left else "USB on the right")
        + "   /   Motor headers below",
        26,
        GRAY,
        "end",
        500,
    )
    return svg


def copper(g: ET.Element, board: Board) -> None:
    for net, layer, points in surface_supplies(board):
        if net == "V12" and layer == "F.Cu":
            draw(
                g,
                "polygon",
                points=" ".join(map(coords, points)),
                fill="#F4A8A4",
                stroke=colour(net),
                stroke_width=0.045,
                fill_rule="evenodd",
                data_net=net,
            )
    shadow = draw(g, "g", fill="#DFE8EF", opacity=0.88)
    edge = draw(g, "g", fill="none", stroke="#8BA0B5", stroke_width=0.045)
    for node, f in board.footprint_items():
        if not f.ref.startswith("H"):
            package_art(node, f, edge, shadow, "part")

    # Back copper first. Keep the halo below all tracks on the same layer.
    for layer in ("B.Cu", "F.Cu"):
        border = draw(g, "g")
        tracks = draw(g, "g", id=layer)
        dashes = draw(g, "g")
        for side, net, a, b, width in board.tracks:
            if side != layer:
                continue
            line(border, a, b, "white", width + 0.09)
            track = line(
                tracks, a, b, colour(net), width, data_net=net, data_layer=layer
            )
            draw(track, "title").text = f"{net} / {layer} / {width:g} mm"
            if layer == "B.Cu":
                line(dashes, a, b, "white", width * 0.31, stroke_dasharray=".29 .31")

    pads = draw(g, "g", id="pads")
    vias = draw(g, "g", id="vias")
    drills = draw(g, "g", id="drills")
    for f in board.footprints:
        for pad in sorted(f.pads, key=lambda p: (p.on_layer("F.Cu"), prod(p.size))):
            if pad.number and (pad.on_layer("F.Cu") or pad.on_layer("B.Cu")):
                land = pad_rect(
                    pads,
                    pad,
                    pad.size,
                    pad.radius,
                    fill="#AFC3D3" if f.ref.startswith("H") else colour(pad.net),
                    data_net=pad.net,
                    data_ref=f.ref,
                    data_pad=pad.number,
                )
                draw(
                    land, "title"
                ).text = f"{f.ref}.{pad.number} / {pad.net or f.fields['Value']}"
                if f.ref.startswith("TP"):
                    # A test pad can be entirely inside a wider power trace.
                    land.set("stroke", "white")
                    land.set("stroke-width", "0.14")
                    land.set("paint-order", "stroke")
            if pad.drill[0]:
                capped = pad.drill[0] == THERMAL_DRILL_MM
                hole = pad_rect(
                    drills,
                    pad,
                    pad.drill,
                    min(pad.drill) / 2,
                    fill=RULE if capped else "white",
                )
                if capped:
                    draw(
                        hole, "title"
                    ).text = f"{f.ref}.{pad.number} / Capped thermal via"
    for v in children(board.tree, "via"):
        (net,) = values(v, "net")
        x, y = point_value(v, "at")
        r = values(v, "size")[0] / 2
        via = draw(
            vias,
            "circle",
            cx=x,
            cy=y,
            r=r,
            fill=colour(net),
            stroke="white",
            stroke_width=0.07,
            paint_order="stroke",
            data_net=net,
        )
        (drill,) = values(v, "drill")
        draw(via, "title").text = f"{net} / Via / {drill:g} mm drill"
        draw(
            vias, "circle", cx=x, cy=y, r=drill / 2, fill="white", pointer_events="none"
        )


# Millimetres relative to each footprint, so annotations follow edits in KiCad.
# The final value is type size. Move captions clear of fine-pitch lands and vias.
_SQUARE_OFFSETS = {
    "U4": (-0.04, 0.04, 0.65),
    "U2": (0.58, 0.65, 0.65),
    "D6": (0, 0.48, 0.70),
    "Q3": (-0.45, 0, 0.95),
    "R32": (0.55, 0, 0.70),
    "R35": (0.55, 0, 0.70),
    "C6": (0, -0.10, 0.65),
    "C11": (0, 0, 0.57),
    "C12": (0, 0, 0.57),
}
OFFSETS: dict[str, dict[str, tuple[float, float, float]]] = {
    "PCW-MC-S3": {
        "TP1": (-0.29, -1.35, 0.65),
        "TP5": (0, -1.18, 0.65),
        "TP6": (1.82, -0.65, 0.65),
        "TP7": (-1.82, 0, 0.65),
        "TP8": (-1.82, 0, 0.65),
        "TP10": (1.82, -0.64, 0.65),
        "TP12": (0, 0.97, 0.65),
        "U2": (0, -2.30, 0.65),
        "U5": (0, -0.51, 0.65),
        "U6": (0, -0.51, 0.65),
        "U7": (0, -0.11, 0.69),
        "Q2": (0.535, -1.355, 0.83),
        "D4": (0, -1.28, 0.70),
        "R12": (0, -0.66, 0.60),
        "R21": (0, 0.66, 0.60),
        "R24": (0, 0, 0.55),
        "C18": (0.775, 0, 0.59),
        "C25": (0, 0, 0.59),
        "C13": (0, 0, 0.59),
        "C19": (0, 0, 0.59),
        "C26": (0, 0, 0.59),
    },
    "PCW-MC-01": {
        "TP1": (0, 1.13, 0.65),
        "TP2": (0, 1.13, 0.65),
        "TP3": (0, 1.13, 0.65),
        "TP4": (-1.6, 0, 0.65),
        "TP5": (0.43, 0.96, 0.55),
        "TP6": (1.6, 0, 0.65),
        "TP7": (0, -1.12, 0.64),
        "TP8": (0, -1.12, 0.64),
        "TP9": (0, 1.12, 0.65),
        "TP10": (0, 1.10, 0.60),
        "TP11": (1.82, 0, 0.63),
        "TP12": (0, 1.14, 0.6),
        "TP13": (0, 1.14, 0.6),
        "TP14": (0, 1.20, 0.64),
        "U5": (-0.04, 0.04, 0.65),
        "C5": (0, -0.1, 0.64),
        "C13": (-0.21, 0.13, 0.54),
        "C14": (0.10, -0.16, 0.54),
        "C15": (0, 0, 0.55),
    },
    "PCW-MC-R5": {
        "TP1": (-1.6, 0, 0.63),
        "TP2": (-1.60, 1.06, 0.62),
        "TP3": (1.6, 0, 0.63),
        "TP4": (2.04, 0.19, 0.62),
        "TP5": (-1.58, 0, 0.67),
        "TP6": (0, 1.17, 0.65),
        "TP7": (1.6, 0, 0.65),
        "TP8": (0, 1.09, 0.65),
        **_SQUARE_OFFSETS,
    },
    "PCW-MC-C3": {
        "TP1": (1.58, 0, 0.61),
        "TP2": (1.58, 0, 0.61),
        "TP3": (-1.82, 0, 0.65),
        "TP4": (-1.82, 0, 0.65),
        "TP5": (-1.75, 0, 0.65),
        "TP6": (1.7, 0, 0.65),
        "TP7": (0, -1.20, 0.64),
        "TP8": (-1.85, 0, 0.65),
        **_SQUARE_OFFSETS,
    },
}


def mark(
    g: ET.Element,
    x: float,
    y: float,
    label: str,
    size: float = 0.68,
    fill: str = GRAY,
    angle: int = 0,
    **attrs: object,
) -> None:
    text(
        g,
        0,
        size * 0.346,
        label,
        transform=f"translate({x} {y}) rotate({angle})",
        colour=fill,
        size=size,
        font_weight=700,
        text_anchor="middle",
        stroke="none" if fill == "white" else "white",
        stroke_width=0.145,
        stroke_linejoin="round",
        paint_order="stroke",
        **attrs,
    )


def label_part(g: ET.Element, board: str, fp: Footprint) -> None:
    ref = fp.ref
    x, y = fp.xy
    value = fp.fields["Value"]
    size = 0.70 if len(ref) == 2 else 0.64
    dx = dy = 0.0
    if ref.startswith("H"):
        size = 0.91
    elif ref == "J1":
        dx, dy, size = (-0.62 if fp.angle < 0 else 0.62), -0.63, 1.35
        mark(g, x + dx, y + 1.52, "USB-C", 0.76)
    elif ref in ("J2", "J3"):
        if any(p.net == "VIN_RAW" for p in fp.pads):
            dx, dy, size = (-8.46 if fp.angle < 0 else 8.46), -0.72, 1.28
            mark(g, x + dx, y + 0.88, "12 V IN", 0.69)
        else:
            dy = -2.48 if fp.angle > 0 else 2.48
            size = 1.14
            mark(g, x, y + dy - 4.55, "SOLENOID", 0.77)
    elif ref in ("J4", "J5"):
        # Label the terminals below the pads, clear of both axes' fan-out.
        pins = [p for p in fp.pads if p.number]
        center = sum(p.xy[0] for p in pins) / len(pins)
        dx, dy, size = center - x - 2.56, 3.47, 1.05
        for p in pins:
            mark(
                g,
                p.xy[0],
                p.xy[1] + 1.72,
                p.net[-2:],
                0.70,
                colour(p.net),
                data_net=p.net,
            )
        mark(g, center + 0.94, y + dy, value, 0.81, colour(pins[0].net))
    elif ref == "SW1":
        size = 1.01
        mark(g, x - 0.6, y + 3.26, "RESET", 0.72)
    elif ref == "U3" and "MINI" in value:
        dy, size = -8.98, 1.52
        mark(g, x, y - 7.24, value.removesuffix("-N4"), 1.0)
    elif ref == "U3" and "WROOM" in value:
        dy, size = (-5.61 if "S3" in value else -5.04), 1.52
        mark(g, x, y - 3.74, value.split("-WROOM")[0], 1.18)
    elif value.startswith("220u"):
        dy, size = -1.75, 1.03
    elif value.startswith(("AO4407", "TMC2209")):
        size = 1.0
    elif value.startswith("0.1R"):
        size = 0.75
    elif ref == "L1":
        size = 1.3
    elif value.startswith("TPS54302"):
        mark(g, x + (-5.5 if board == "PCW-MC-S3" else -3.78), y - 3.0, "BUCK")
        if board == "PCW-MC-S3":
            mark(g, x + 3.75, y - 4.57, "12V")
    elif value.endswith("3V3 PWR"):
        if board in {"PCW-MC-S3", "PCW-MC-C3"}:
            mark(g, x + 2.30, y, "PWR")
        else:
            mark(g, x, y + (1.6 if board == "PCW-MC-01" else -1.58), "PWR")
    elif board == "PCW-MC-S3" and ref.startswith("TP"):
        dx, size = 1.82, 0.65
    elif board == "PCW-MC-R5" and ref == "TP4":
        # The half-size boot pad sits immediately beside Y STEP.
        line(
            g,
            (x + 0.31, y),
            (x + 1.27, y + 0.19),
            GRAY,
            0.055,
            stroke_dasharray=".09 .1",
        )
    elif ref == "F1":
        size = 0.88
    dx, dy, size = OFFSETS[board].get(ref, (dx, dy, size))
    cell = draw(g, "g", id="ref-" + ref)
    draw(cell, "title").text = f"{ref} / {value}"
    mark(cell, x + dx, y + dy, ref, size, INK, data_designator=ref)


def pin_labels(g: ET.Element, board: str, fp: Footprint) -> None:
    x, y = fp.xy
    # Keep the short names on their own lands. D+ and IO0 would otherwise
    # look like captions for the adjacent bottom row of the S3 module.
    on_pad = {"USB_DM": "D−", "USB_DP": "D+", "ESP_EN": "EN", "BOOT_N": "IO0"}
    s3 = board == "PCW-MC-S3"
    if s3:
        bottom = {
            "JTAG_SEL": "IO3",
            "ACTUATOR_ARM": "ARM 9",
            "X_DIR": "DIR 10",
            "X_STEP": "STEP 11",
            "DRV_DISABLE_CMD": "DIS 12",
            "TMC_TX": "TX 13",
            "TMC_BUS": "RX 14",
            "Y_DIR": "DIR 21",
            "Y_STEP": "STEP 47",
            "SOL_CMD": "SOL 48",
        }
        side = {}
    elif board == "PCW-MC-01":
        bottom = {"DRV_DISABLE_CMD": "DIS 13"}
        side = {
            "SOL_CMD": "SOL 32",
            "X_STEP": "STEP 25",
            "X_DIR": "DIR 26",
            "ACTUATOR_ARM": "ARM 27",
            "TMC_BUS": "RX 16",
            "TMC_TX": "TX 17",
            "Y_STEP": "STEP 21",
            "Y_DIR": "DIR 22",
        }
    else:
        return  # C3 and R5 use the footer.

    for pad in fp.pads:
        net = pad.net
        px, py = pad.xy
        if net in on_pad:
            mark(
                g,
                px,
                py,
                on_pad[net],
                0.63,
                "white",
                data_net=net,
                pointer_events="none",
            )
        elif net in bottom:
            mark(
                g,
                px,
                y + (6.55 if s3 else 7.22),
                bottom[net],
                0.63,
                colour(net),
                -90,
                data_net=net,
            )
        elif net in side:
            dx, dy = (4.83 if px < x else -3.45), 0.0
            if net == "SOL_CMD":  # Clear the MC-01 module's thermal pad.
                dx, dy = 3.26, -0.31
            mark(g, px + dx, py + dy, side[net], 0.63, colour(net), data_net=net)


def routing_reference(board: Board) -> ET.Element:
    x, y, width, height = board_bounds(board_edges(board))
    usb_left = board.by_ref["J1"].xy[0] < x + width / 2
    svg = frame(board, width, height, usb_left)
    shift = 16 if usb_left else -16
    g = draw(
        svg,
        "g",
        transform=f"translate({72 + shift} {193 + antenna_margin(board)}) scale(36) translate({-x} {-y})",
    )
    rect(g, x, y, width, height, fill="#F4F8FC", stroke="#889EB1", stroke_width=0.062)
    copper(g, board)
    labels = draw(g, "g", id="references")
    for fp in board.footprints:
        label_part(labels, board.name, fp)
        if fp.ref == "U3":
            pin_labels(labels, board.name, fp)
    return svg


def write_routing_reference(out: Path, board: Board) -> None:
    from resvg_py import svg_to_bytes

    path = out / "routing-reference.svg"
    save(routing_reference(board), path)
    path.with_suffix(".png").write_bytes(svg_to_bytes(svg_path=str(path), width=4096))
