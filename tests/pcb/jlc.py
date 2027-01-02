"""JLCPCB prototype process checks and single-board order files."""

import csv
import re
from collections import Counter
from itertools import combinations
from math import dist
from pathlib import Path

from shapely import box, get_parts, union_all
from shapely.geometry.base import BaseGeometry

from pcb.tools.board_data import (
    GERBERS,
    THERMAL_DRILL_MM,
    fitted_parts,
    pad_center,
    read_catalog,
    require,
)
from pcb.tools.inspection_views import component_boxes
from pcb.tools.kicad_board import Board, Footprint, children, rotate, values

# Expected pin 1 land center relative to the 0° EasyEDA origin, in mm with +Y down.
# Keep these independent of the angles and offsets used to generate the CPL.
PIN_ONE_MM = {
    "C2838502": (-5.90, -4.00),  # MINI-1, relative to the centre of the land array
    "C3013946": (-8.7500, -8.8950),  # WROOM-1U, measured from the pad field center
    # ESP32-C3FH4 land centers are 0.05 mm farther out in KiCad on all four sides.
    "C2858491": (-2.4000 - 0.0500, -1.7501),
    "C5444549": (-1.1001, 0.8500),  # 40 MHz crystal
    "C916074": (-0.7490, 0.0),  # LED cathode
}

# Applicable rows of https://jlcpcb.com/help/article/minimum-spacing-for-smd-components
# Distances in mm. 0603 and 0805 use identical limits in this subset.
SPACING = {
    "0402": (0.15, 0.18, 0.25, 1.0, 0.4, 0.2),
    "0603": (0.18, 0.18, 0.25, 1.0, 0.4, 0.2),
    "1206": (0.25, 0.25, 0.35, 1.0, 0.4, 0.2),
    "QFN": (1.00, 1.00, 1.00, 1.0, 1.0, 1.0),
    "SOP": (0.40, 0.40, 0.40, 1.0, 0.5, 0.4),
    "SOT": (0.20, 0.20, 0.20, 1.0, 0.4, 0.4),
}


# Preserve the accepted minimum gaps in mm for the original MC-01 only.
MC01_GAPS = {
    ("C24", "U9"): 0.525,
    ("C25", "U9"): 0.805,
    ("C26", "U9"): 0.869626,
    ("C31", "U10"): 0.525,
    ("C32", "U10"): 0.805,
    ("C33", "U10"): 0.869626,
    ("R32", "U9"): 0.750,
    ("R33", "U9"): 0.750,
    ("R37", "U10"): 0.750,
    ("R38", "U10"): 0.750,
    ("C13", "U4"): 0.720,
    ("C15", "U4"): 0.496815,
    ("R12", "U4"): 0.766942,
    ("R13", "U4"): 0.395,
    ("R14", "U4"): 0.965,
    ("R9", "U4"): 0.727083,
}


def check_spacing(board: Board, catalog: Path) -> None:
    """Measure both component bodies and protruding lands for listed packages."""
    packages = read_catalog(catalog)
    bodies = component_boxes(board, (0, 0, 0, 0))
    envelopes, groups = {}, {}
    for part in board.footprints:
        if "smd" not in part.attributes:
            continue
        package = packages[part.fields["LCSC"]]["Package"].split("-")[0]
        group = {"0805": "0603", "TSOT": "SOT"}.get(package, package)
        if group not in SPACING:
            continue
        groups[part.ref] = group
        envelopes[part.ref] = union_all(
            [box(*bodies[part.ref])]
            + [box(*p.bounds(p.size)) for p in part.pads if p.on_layer("F.Cu")]
        )
    baseline = MC01_GAPS if board.name == "PCW-MC-01" else {}
    for a, b in combinations(sorted(envelopes), 2):
        gap = envelopes[a].distance(envelopes[b])
        target = SPACING[groups[a]][tuple(SPACING).index(groups[b])]
        minimum = baseline.get((a, b), target)
        require(
            gap >= minimum - 1e-6,
            f"{a} to {b} is {gap:.4f} mm, below the minimum of {minimum} mm",
        )


def check_process(board: Board, catalog: Path) -> None:
    """Check process choices that KiCad's general clearance rules do not cover."""
    original = board.name == "PCW-MC-01"
    esd = board.ref_on("U", "USB_VBUS")
    land, stroke = (0.20, 0.12) if original else (0.25, 0.15)
    signals = {"1", "2", "4", "5", "6", "7", "9", "10"}
    (setup,) = children(board.tree, "setup")
    (stack,) = children(setup, "stackup")
    # Only MC-01 allows an unspecified finish in the KiCad stackup.
    finish = values(stack, "copper_finish")[0]
    require(
        finish == "ENIG" or (original and finish == "None"), "Review the copper finish"
    )
    default = values(setup, "tenting")
    for via in children(board.tree, "via"):
        (drill,) = values(via, "drill")
        require(
            0.30 <= drill <= 0.40 and round(drill, 3) != THERMAL_DRILL_MM,
            f"Routed via at {values(via, 'at')} has a {drill} mm drill. "
            "Use 0.30–0.40 mm and reserve 0.32 mm for thermal pads.",
        )
        tent = values(via, "tenting", default)
        require(
            all(str(values(tent, side)[0]) == "yes" for side in ("front", "back")),
            f"Check both sides of the tented via at {values(via, 'at')}",
        )

    for node in [board.tree, *children(board.tree, "footprint")]:
        for item in node[1:]:
            if not isinstance(item, list) or not children(item, "stroke"):
                continue
            if values(item, "layer", []) in (["F.SilkS"], ["B.SilkS"]):
                width = values(values(item, "stroke"), "width")[0]
                # The rear logo is solid artwork without an outline stroke.
                if width == 0 and str(values(item, "fill", ["no"])[0]) == "yes":
                    continue
                require(
                    width >= stroke,
                    f"Silkscreen stroke under {stroke} mm at {values(item, 'uuid')}",
                )

    parts = {f.ref: f for f in board.footprints}
    for part in parts.values():
        for pad in part.pads:
            label = f"{part.ref}.{pad.number}"
            if pad.kind == "smd" and pad.on_layer("F.Cu"):
                minimum = land if part.ref == esd and pad.number in signals else 0.25
                require(min(pad.size) >= minimum, f"Small SMT copper land at {label}")
            if pad.kind == "np_thru_hole":
                require(min(pad.drill) >= 0.50, f"Small NPTH at {label}")
            if pad.kind == "thru_hole":
                w, h = sorted(pad.drill)
                require(
                    w == h or (w >= 0.35 and h >= 2 * w),
                    f"Check plated slot at {label}",
                )
                ring = min(a - d for a, d in zip(pad.size, pad.drill, strict=True)) / 2
                require(ring >= 0.15 - 1e-6, f"Small plated hole ring at {label}")

    pads = parts[esd].pads
    copper = {
        p.xy
        for p in pads
        if p.number in signals and p.size == (0.565, land) and p.on_layer("F.Cu")
    }
    paste = {p.xy for p in pads if p.on_layer("F.Paste") and p.size == (0.565, 0.20)}
    require(
        len(copper) == 8 and copper == paste, f"Check {esd} lands and stencil alignment"
    )
    check_spacing(board, catalog)


def check_usb_placement(jack: Footprint, x: float, y: float, angle: float) -> None:
    """The connector body centre is the CPL datum on all board variants."""
    holes = {
        (round(p.xy[0] - x, 3), round(p.xy[1] - y, 3)) for p in jack.pads if p.drill[0]
    }
    # The connector faces left on the S3. Verify both mounting slots
    # and locating pegs independently of the JLC catalog axis calculation.
    facing = 1 if jack.angle == 90 else -1
    expected = {
        (facing * dx, side * dy)
        for dx, dy in ((-2.60, 2.89), (-3.10, 4.325), (1.08, 4.325))
        for side in (-1, 1)
    }
    require(
        abs(jack.angle) == 90 and angle == jack.angle % 360 and holes == expected,
        "Check J1 rotation and mounting holes",
    )


def check_mini_placement(
    x: float, y: float, angle: float, plots: dict[str, BaseGeometry]
) -> None:
    """Check C2838502 against the actual mask and stencil, excluding the antenna."""
    require(angle == 0, "The MINI-1 antenna must face the top edge")
    region = box(x - 6.6, y - 5.6, x + 6.6, y + 5.6)
    mask = plots["gts"].intersection(region)
    paste = plots["gtp"].intersection(region)
    for layer in (mask, paste):
        require(len(get_parts(layer)) == 52 + 9, "Check MINI-1 openings")
        # The clipped ground land has an offset paste window. Use the array bounds.
        left, top, right, bottom = layer.bounds
        require(
            abs((left + right) / 2 - x) <= 0.0005
            and abs((top + bottom) / 2 - y) <= 0.0005,
            "CPL centre differs from the MINI-1 pad array",
        )
    require(mask.covers(paste), "MINI-1 paste extends outside mask")
    for land in get_parts(mask):
        require(
            len(get_parts(paste.intersection(land))) == 1,
            f"Check MINI-1 stencil at {land.centroid}",
        )


def check_order(
    board: Board, cam: Path, root: Path, plots: dict[str, BaseGeometry]
) -> None:
    """Cross-check the final portal inputs against the design and the fill map."""
    catalog = read_catalog(root / "jlc-parts.csv")
    order = root / "output/jlc"
    fabrication = order / "fabrication"
    prefix = f"PHYSICLAW-{board.name}"
    with (fabrication / f"{prefix}.d356").open(encoding="ascii") as stream:
        require(
            stream.readline().split() == ["P", "JOB", board.name], "Wrong IPC-D-356 job"
        )
    with (order / f"{prefix}-BOM.csv").open(newline="", encoding="utf-8") as stream:
        header, *rows = csv.reader(stream)
    require(header[-1] == "嘉立创元件编号", "Unexpected part number column")

    # Check the exported group quantities against placements, including THT.
    fitted = fitted_parts(board)
    require(fitted["J1"].fields["LCSC"] == "C165948", "Unexpected USB connector")
    references = []
    for mpn, group, package, qty, code in rows:
        refs = group.split(",")
        require(len(refs) == int(qty), f"Incorrect quantity for {mpn}")
        require(package == catalog[code]["Package"], f"Incorrect package for {mpn}")
        for ref in refs:
            fields = fitted[ref].fields
            require(
                (fields["MPN"], fields["LCSC"]) == (mpn, code), f"BOM mismatch at {ref}"
            )
        references.extend(refs)
    with (order / f"{prefix}-CPL-mm.csv").open(newline="", encoding="utf-8") as stream:
        placements = list(csv.DictReader(stream))
    require(
        Counter(references)
        == Counter(r["Designator"] for r in placements)
        == Counter(fitted.keys()),
        "Missing or duplicated JLCPCB designator",
    )
    bodies = component_boxes(board, (0, 0, 0, 0))
    for row in placements:
        ref = row["Designator"]
        footprint = fitted[ref]
        part = catalog[footprint.fields["LCSC"]]
        x, y = float(row["Mid X"]), -float(row["Mid Y"])
        angle = float(row["Rotation"])
        if ref == "J1":
            check_usb_placement(footprint, x, y, angle)
        if part["LCSC"] == "C2838502":
            check_mini_placement(x, y, angle, plots)
        if pin_one := PIN_ONE_MM.get(part["LCSC"]):
            px, py = rotate(*pin_one, angle)
            # Allow for small residual differences between the two land patterns.
            require(
                dist((x + px, y + py), pad_center(footprint, "1")) < 0.05,
                f"CPL places pin 1 off its land at {ref}",
            )
        dx, dy = rotate(
            float(part.get("CPL offset X mm") or 0),
            float(part.get("CPL offset Y mm") or 0),
            footprint.angle,
        )
        # Apply the exported rotation to the catalog axis and compare it to the lands.
        a = pad_center(footprint, part["From pad"])
        b = pad_center(footprint, part["To pad"])
        span = dist(a, b)
        axis = rotate(span, 0, angle + float(part["Catalog axis CCW deg"]))
        left, top, right, bottom = bodies[ref]
        # The CPL rounds positions to 0.001 mm and rotations to 0.001 degrees.
        require(
            row["Layer"] == "Top"
            and 0 <= angle < 360
            and left <= x <= right
            and top <= y <= bottom
            and abs(x - dx - footprint.xy[0]) <= 0.000501
            and abs(y - dy - footprint.xy[1]) <= 0.000501
            and span > 0
            and dist(axis, (b[0] - a[0], b[1] - a[1])) <= 1e-5 * span,
            f"Unexpected side, centroid or rotation for {ref}",
        )

    # The two drill files and selective fill layer complete the Gerber set.
    require(
        Counter(p.suffix[1:] for p in cam.iterdir())
        == Counter((*GERBERS, "drl", "drl", "gbr")),
        "Unexpected JLCPCB manufacturing layer set",
    )
    fill = (cam / "sk.gbr").read_text(encoding="ascii")
    fill_and_cap = fabrication / f"{prefix}-fill-and-cap.csv"
    with fill_and_cap.open(newline="", encoding="utf-8") as stream:
        expected = Counter(
            (round(float(r["Gerber_X_mm"]) * 1e6), round(float(r["Gerber_Y_mm"]) * 1e6))
            for r in csv.DictReader(stream)
        )
    flashes = re.findall(r"^X(-?\d+)Y(-?\d+)D03\*$", fill, re.M)
    require(
        "%TF.FileFunction,Viafill*%" in fill
        and f"%ADD10C,{THERMAL_DRILL_MM:.3f}*%" in fill
        and Counter((int(x), int(y)) for x, y in flashes) == expected,
        "Selective via-fill Gerber differs from the thermal hole map",
    )
