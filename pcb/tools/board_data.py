"""Build the assembly tables and verify plotted manufacturing geometry."""

import csv
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from pcb.tools.kicad_board import Board, Footprint, Pad, Point, rotate, values

type CappedDrill = tuple[float, float, float]
type _DrillHit = tuple[Point, Point, float]
type _PlacementAudit = tuple[
    str, str, str, str, float, float, str, str, str, str, str, str
]

THERMAL_DRILL_MM = 0.32

GERBERS = {
    "gtl": "Copper,L1,Top",
    "g1": "Copper,L2,Inr",
    "g2": "Copper,L3,Inr",
    "gbl": "Copper,L4,Bot",
    "gts": "Soldermask,Top",
    "gbs": "Soldermask,Bot",
    "gtp": "Paste,Top",
    "gto": "Legend,Top",
    "gbo": "Legend,Bot",
    "gm1": "Profile,NP",
}


def jlc_prefix(pcb: Path) -> str:
    return f"PHYSICLAW-{pcb.stem}"


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def write_csv(
    path: Path, headers: Iterable[str], rows: Iterable[Iterable[object]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def ref_key(ref: str) -> tuple[str, int]:
    match = re.fullmatch(r"([A-Z]+)([0-9]+)", ref)
    if match is None:
        raise ValueError(f"Expected a reference such as R1, got {ref!r}")
    prefix, number = match.groups()
    return prefix, int(number)


def pad_center(footprint: Footprint, number: str) -> Point:
    points = [p.xy for p in footprint.pads if p.number == number and p.on_layer("F.Cu")]
    require(points, f"{footprint.ref} has no copper pad {number}")
    # SW1 uses two lands per electrical terminal. Their midpoint identifies the row.
    xs, ys = zip(*points, strict=True)
    return sum(xs) / len(points), sum(ys) / len(points)


def placement(
    footprint: Footprint, part: Mapping[str, str], row: Mapping[str, str]
) -> tuple[tuple[str, str, str, str, str], _PlacementAudit]:
    ref = footprint.ref
    x, y = footprint.xy
    native = footprint.angle
    require(
        row["Side"] == "top"
        and footprint.layer == "F.Cu"
        and abs(float(row["PosX"]) - x) < 0.00001
        and abs(float(row["PosY"]) + y) < 0.00001
        and abs(math.remainder(float(row["Rot"]) - native, 360)) < 0.00001,
        "Native placement readback failed at " + ref,
    )
    require(
        part["Catalog footprint ID"]
        and part["From pad"]
        and part["To pad"]
        and part["Catalog axis CCW deg"] in {"0", "90", "180", "270"},
        "Missing catalog orientation for " + ref,
    )
    start, end = (pad_center(footprint, part[key]) for key in ("From pad", "To pad"))
    dx, dy = end[0] - start[0], start[1] - end[1]  # CAD Y down to Gerber Y up
    require(math.hypot(dx, dy) > 0.1, "Coincident orientation pads at " + ref)
    axis = math.degrees(math.atan2(dy, dx))
    angle = round(axis - float(part["Catalog axis CCW deg"]), 3) % 360
    offset_x, offset_y = rotate(
        float(part.get("CPL offset X mm") or 0),
        float(part.get("CPL offset Y mm") or 0),
        native,
    )
    x += offset_x
    y += offset_y
    cpl = (ref, f"{x:.3f}", f"{-y:.3f}", "Top", f"{angle:.3f}")
    audit = (
        ref,
        part["LCSC"],
        *cpl[1:3],
        native,
        angle,
        part["From pad"],
        f"{start[0]:.3f}",
        f"{-start[1]:.3f}",
        part["To pad"],
        f"{end[0]:.3f}",
        f"{-end[1]:.3f}",
    )
    return cpl, audit


def read_catalog(package_table: Path) -> dict[str, dict[str, str]]:
    with package_table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    catalog = {row["LCSC"]: row for row in rows}
    require(len(catalog) == len(rows), "Duplicate LCSC code in package table")
    return catalog


def fitted_parts(board: Board) -> dict[str, Footprint]:
    return {
        f.ref: f
        for f in board.footprints
        if not f.attributes.intersection({"board_only", "dnp"})
    }


def schematic_parts(board: Board, netlist: Path) -> dict[str, ET.Element]:
    """Match each fitted reference to its specific KiCad symbol, even for identical parts."""
    schematic = {}
    for component in ET.parse(netlist).findall("./components/comp"):
        ref = component.attrib["ref"]
        if ref.startswith("#") or component.find("property[@name='dnp']") is not None:
            continue
        require(ref not in schematic, f"Duplicate schematic reference {ref}")
        schematic[ref] = component

    parts = fitted_parts(board)
    require(
        parts.keys() == schematic.keys(),
        f"Fitted references differ: PCB only {sorted(parts.keys() - schematic.keys())}, "
        f"schematic only {sorted(schematic.keys() - parts.keys())}",
    )
    for node, part in board.footprint_items():
        if part.ref in parts:
            # The final path component is the UUID of the symbol on its sheet.
            symbol = values(node, "path", [""])[0].rsplit("/", 1)[-1]
            require(
                bool(symbol) and symbol == schematic[part.ref].findtext("tstamps"),
                f"PCB reference {part.ref} points to a different schematic symbol",
            )
    return schematic


def assembly(
    board: Board,
    netlist: Path,
    native_positions: Path,
    package_table: Path,
    out: Path,
    *,
    bom_path: Path,
    cpl_path: Path,
) -> dict[str, int]:
    parts = fitted_parts(board)
    schematic = schematic_parts(board, netlist)
    catalog = read_catalog(package_table)
    with native_positions.open(encoding="utf-8") as stream:
        positions = list(csv.DictReader(stream))
    native = {row["Ref"]: row for row in positions}
    require(
        len(positions) == len(parts) and native.keys() == parts.keys(),
        "KiCad placement export does not cover the fitted parts",
    )
    placements, audit = [], []
    grouped = defaultdict(list)
    lines = []
    wave_count = 0
    for ref in sorted(parts, key=ref_key):
        f = parts[ref]
        c = schematic[ref]
        fields = {field.get("name"): field.text for field in c.findall("fields/field")}
        mpn, code = fields.get("MPN"), fields.get("LCSC")
        if not mpn or not code:
            raise ValueError(f"{ref}: enter both MPN and LCSC in the schematic")
        land = f.land
        require(
            all(f.fields[k] == fields[k] for k in ("MPN", "LCSC"))
            and f.fields.get("Manufacturer", "") == (fields.get("Manufacturer") or "")
            and f.fields.get("Datasheet", "") == c.findtext("datasheet", "")
            and f.fields["Value"] == c.findtext("value")
            and land == c.findtext("footprint"),
            "PCB/schematic identity mismatch at " + ref,
        )
        require(code in catalog, f"{ref}: add {code} to jlc-parts.csv")
        part = catalog[code]
        require(
            part["MPN"] == mpn and part["KiCad footprint"] == land.split(":", 1)[1],
            "Catalog identity or footprint mismatch at " + ref,
        )
        if "smd" in f.attributes:
            process = "SMT"
        else:
            require(
                "through_hole" in f.attributes, "Undefined assembly process at " + ref
            )
            process = "Wave"
            wave_count += 1
        cpl, evidence = placement(f, part, native[ref])
        placements.append(cpl)
        audit.append(evidence)
        grouped[(process, mpn, code, part["Package"])].append(ref)
        lines.append((ref, mpn, code, f.fields["Value"], land, process))
    require(
        set(catalog) == {r[2] for r in lines},
        "Supplier package table contains unused codes",
    )
    write_csv(
        out / "assembly.csv",
        ["Reference", "MPN", "LCSC", "Value", "Footprint", "Process"],
        lines,
    )
    write_csv(
        cpl_path,
        ["Designator", "Mid X", "Mid Y", "Layer", "Rotation"],
        placements,
    )
    write_csv(
        out / "placement-review.csv",
        [
            "Designator",
            "LCSC",
            "Mid X mm",
            "Mid Y mm",
            "KiCad deg",
            "JLC deg",
            "From pad",
            "From X mm",
            "From Y mm",
            "To pad",
            "To X mm",
            "To Y mm",
        ],
        audit,
    )
    bom_by_process = defaultdict(list)
    purchase = []
    for (process, mpn, code, package), refs in sorted(grouped.items()):
        designators = ",".join(refs)
        bom_by_process[process].append((mpn, designators, package, len(refs), code))
        purchase.append(
            (
                mpn,
                code,
                len(refs),
                designators,
                package,
                process,
                catalog[code]["Component"],
                catalog[code]["Specification"],
            )
        )
    for path, rows in (
        (bom_path, bom_by_process["SMT"] + bom_by_process["Wave"]),
        (out / "tht-bom.csv", bom_by_process["Wave"]),
    ):
        write_csv(
            path,
            ["Comment", "Designator", "Footprint", "Quantity", "嘉立创元件编号"],
            rows,
        )
    write_csv(
        out / "purchase.csv",
        [
            "MPN",
            "LCSC",
            "Quantity",
            "Designators",
            "Package",
            "Process",
            "Component",
            "Specification",
        ],
        purchase,
    )
    return {
        "fitted": len(parts),
        "SMT": len(parts) - wave_count,
        "THT": wave_count,
        "MPNs": len(catalog),
        "SMT_MPNs": len(bom_by_process["SMT"]),
        "wave_soldered": wave_count,
        "placements_with_rotation_correction": sum(
            abs(math.remainder(row[5] - row[4], 360)) > 0.001 for row in audit
        ),
    }


def drill_hit(start: Point, end: Point, diameter: float) -> _DrillHit:
    """Identify a drill by its unordered cutter endpoints at Excellon precision."""
    a, b = sorted((round(x, 3), round(y, 3)) for x, y in (start, end))
    return a, b, round(diameter, 3)


def pad_drill_hit(pad: Pad) -> _DrillHit:
    w, h = pad.drill
    diameter = min(w, h)
    dx, dy = rotate((w - diameter) / 2, (h - diameter) / 2, pad.angle)
    x, y = pad.xy
    return drill_hit((x - dx, y - dy), (x + dx, y + dy), diameter)


def read_drill(path: Path) -> list[_DrillHit]:
    """Read KiCad's metric round hits and G85 slots in board coordinates."""
    text = path.read_text(encoding="utf-8")
    require("METRIC" in text and "G90" in text, "Unexpected drill format")
    tools = dict(re.findall(r"^T(\d+)C([\d.]+)$", text, re.M))
    result = []
    point = r"X(-?[\d.]+)Y(-?[\d.]+)"
    diameter: float | None = None
    for line in text.splitlines():
        selection = re.fullmatch(r"T(\d+)", line)
        if selection:
            diameter = float(tools[selection[1]])
        if not line.startswith("X"):
            continue
        match = re.fullmatch(point + "(?:G85" + point + ")?", line)
        if match is None:
            raise ValueError("Unsupported drill record: " + line)
        if diameter is None:
            raise ValueError(f"Drill hit before tool selection: {line}")
        start = (float(match[1]), -float(match[2]))
        end = start if match[3] is None else (float(match[3]), -float(match[4]))
        result.append(drill_hit(start, end, diameter))
    return result


def write_via_fill_layer(
    path: Path, holes: Iterable[tuple[str, str, float, float, float]]
) -> None:
    lines = [
        "G04 IPC-4761 Type VII - epoxy resin fill and copper cap both sides*",
        "G04 Preserve the supplied solder mask layers*",
        "%TF.SameCoordinates,Original*%",
        "%TF.FileFunction,Viafill*%",
        "%TF.FilePolarity,Positive*%",
        "%FSLAX46Y46*%",
        "%MOMM*%",
    ]
    by_drill = defaultdict(list)
    for _, _, x, y, diameter in holes:
        by_drill[diameter].append((x, y))
    apertures = list(enumerate(sorted(by_drill), start=10))
    for code, diameter in apertures:
        lines.append(f"%ADD{code}C,{diameter:.3f}*%")
    lines.append("%LPD*%")
    for code, diameter in apertures:
        lines.append(f"D{code}*")
        lines.extend(
            f"X{round(x * 1_000_000)}Y{round(y * 1_000_000)}D03*"
            for x, y in by_drill[diameter]
        )
    lines.append("M02*")
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def rounded_geometry(rows: Iterable[Iterable[float]]) -> Counter[tuple[float, ...]]:
    """Compare measured geometry at 1 µm precision, including duplicate features."""
    return Counter(tuple(round(value, 3) for value in row) for row in rows)


def geometry(
    board: Board,
    cam: Path,
    fill_and_cap: Path,
    out: Path,
    *,
    thermal_counts: Mapping[str, int],
) -> tuple[dict[str, int], set[CappedDrill]]:
    """Verify plated and unplated drills and return the fill map in board coordinates."""
    # Match KiCad's conversion from integer nanometres at half-micron boundaries.
    plated = []
    for x, y, drill in board.vias:
        at = round(x * 1e6) * 1e-6, round(y * 1e6) * 1e-6
        plated.append(drill_hit(at, at, drill))
    expected = {"PTH": plated, "NPTH": []}
    require(
        not board.capped_vias,
        "Only the footprint thermal holes may be filled and capped",
    )
    thermals, probes = [], []
    for f in board.footprints:
        ref = f.ref
        for pad in f.pads:
            x, y = pad.xy
            if ref.startswith("TP"):
                probes.append(
                    (
                        ref,
                        pad.net,
                        "Top" if pad.on_layer("F.Cu") else "Bottom",
                        x,
                        y,
                    )
                )
            w, h = pad.drill
            if not w:
                continue
            kind = "NPTH" if pad.kind == "np_thru_hole" else "PTH"
            if kind == "PTH" and w != h:
                require(
                    max(w, h) >= 2 * min(w, h),
                    f"{ref}.{pad.number}: JLC plated slot length must be at least twice its width",
                )
            expected[kind].append(pad_drill_hit(pad))
            if ref in thermal_counts:
                require(
                    kind == "PTH" and pad.net == "GND" and w == h == THERMAL_DRILL_MM,
                    "Unexpected exposed-pad drill",
                )
                thermals.append((ref, pad.number, x, -y, w))
    require(
        Counter(row[0] for row in thermals) == thermal_counts,
        "Thermal-hole counts differ from the board process specification",
    )
    observed = {kind: read_drill(next(cam.glob(f"*-{kind}.drl"))) for kind in expected}
    require(
        sum(
            row[2] == THERMAL_DRILL_MM for drills in observed.values() for row in drills
        )
        == len(thermals),
        "The 0.32 mm drill is reserved for the filled and capped thermal holes",
    )

    for kind, native in expected.items():
        require(
            Counter(observed[kind]) == Counter(native),
            kind + " drill geometry differs from CAD",
        )
    holes = sorted(thermals)
    capped = {(x, -y, d) for _, _, x, y, d in holes}
    plated_drills = Counter(observed["PTH"])
    require(
        len(capped) == len(holes)
        and all(plated_drills[drill_hit((x, y), (x, y), d)] == 1 for x, y, d in capped),
        "Via-fill locations must match unique plated drills",
    )
    write_csv(
        fill_and_cap,
        ["Reference", "Pad", "Gerber_X_mm", "Gerber_Y_mm", "Drill_mm"],
        holes,
    )
    write_via_fill_layer(cam / "sk.gbr", holes)
    require(probes, "Missing PCB test points")
    probes.sort(key=lambda row: ref_key(row[0]))
    write_csv(
        out / "probe-points.csv",
        ["Reference", "Net", "Side", "CAD_X_mm", "CAD_Y_down_mm"],
        probes,
    )
    counts = {
        "PTH_including_slots": len(expected["PTH"]),
        "NPTH": len(expected["NPTH"]),
        "plated_slots": sum(start != end for start, end, _ in expected["PTH"]),
        "filled_and_capped": len(holes),
        "test_pads": len(probes),
    }
    return counts, capped


def check_paste(board: Board, path: Path) -> dict[str, int]:
    """Compare KiCad's plotted flashes with native paste land shapes at 1 µm."""
    text = path.read_text(encoding="utf-8")
    require(
        "%MOMM*%" in text and "%FSLAX46Y46*%" in text and "G36*" not in text,
        "Unsupported stencil format",
    )
    apertures = {}
    for num, kind, args in re.findall(r"%ADD(\d+)(RoundRect|R|C|O),([^*]+)\*%", text):
        a = list(map(float, args.split("X")))
        if kind == "RoundRect":
            r = a[0]
            xs, ys = a[1:9:2], a[2:9:2]
            w, h = max(xs) - min(xs) + 2 * r, max(ys) - min(ys) + 2 * r
        else:
            w, h = a[0], a[0] if kind == "C" else a[1]
            r = min(w, h) / 2 if kind in {"C", "O"} else 0
        apertures[num] = (w, h, r)
    observed, expected = [], []
    tool: str | None = None
    for line in text.splitlines():
        m = re.fullmatch(r"D(\d+)\*", line)
        if m:
            tool = m[1]
        if line.endswith("D03*"):
            m = re.fullmatch(r"X(-?\d+)Y(-?\d+)D03\*", line)
            if m is None:
                raise ValueError("Unsupported paste flash")
            if tool is None:
                raise ValueError(f"Paste flash before aperture selection: {line}")
            observed.append((int(m[1]) / 1e6, -int(m[2]) / 1e6, *apertures[tool]))
    # Mirrored USB connector pins can share a single stencil opening.
    openings = set()
    for f in board.footprints:
        for pad in f.pads:
            if not pad.on_layer("F.Paste"):
                continue
            angle = pad.angle % 180
            openings.add((pad.xy, pad.size, angle, pad.radius))
            require(
                min(abs(angle - n) for n in (0, 90, 180)) < 0.00001,
                "Non-orthogonal paste aperture",
            )
            require(
                pad.shape in {"rect", "roundrect", "circle", "oval"},
                "Unsupported paste shape: " + pad.shape,
            )
            w, h = pad.size
            r = pad.radius
            if abs(angle - 90) < 0.00001:
                w, h = h, w
            expected.append((*pad.xy, w, h, r))

    require(
        rounded_geometry(observed) == rounded_geometry(expected),
        "Stencil apertures differ from native CAD",
    )
    counts = {"stencil_apertures": len(openings)}
    if len(openings) != len(observed):
        counts["stencil_flashes"] = len(observed)
    return counts
