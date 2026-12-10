# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow==13.0.0", "sexpdata==1.0.2"]
# ///
"""Generate v1.0 JLC order files and first-article review outputs."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from platform import python_version
from time import perf_counter
from typing import Protocol
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

# Locate the pcb package when this file runs as a standalone script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb.tools.board_data import (
    CappedDrill,
    assembly,
    check_paste,
    geometry,
    read_capped_drills,
    require,
)
from pcb.tools.board_explorer import write_board_pages
from pcb.tools.inspection_views import (
    COPPER_COLOURS,
    PAPER,
    SVG,
    append_artwork,
    board_bounds,
    board_edges,
    component_reference,
    draw,
    drill_map,
    mask_and_paste,
    panel_drawing,
    probe_map,
    save,
    shapes,
    text,
    usb_review,
)
from pcb.tools.kicad_board import Board
from pcb.tools.kicad_cli import find_cli, kicad_environment


class Run(Protocol):
    def __call__(self, *args: str | Path, capture: bool = False) -> str | None: ...


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
BOARD = "PCW-MC-01"
DIST_PREFIX = "PHYSICLAW-JLC"
LAYERS = (
    "F.Cu,In1.Cu,In2.Cu,B.Cu,F.Mask,B.Mask,F.Paste,F.Silkscreen,B.Silkscreen,Edge.Cuts"
)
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


def styled(label: str, colour: str) -> str:
    if (
        sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") not in (None, "dumb")
    ):
        return f"\033[{colour}m{label}\033[0m"
    return label


def stage(number: int, description: str) -> None:
    print(f"{styled(f'[{number}/5]', '36')} {description}", flush=True)


def check_design(
    run: Run, editor: str, check: str, report: Path, source: Path, *options: str
) -> None:
    try:
        run(
            editor,
            check,
            *options,
            "--format",
            "json",
            "--severity-all",
            "--exit-code-violations",
            "-o",
            report,
            source,
        )
    except subprocess.CalledProcessError:
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        sections = (data, *data.get("sheets", []))
        issues = (
            issue
            for section in sections
            for key in ("violations", "unconnected_items", "schematic_parity")
            for issue in section.get(key, [])
        )
        for issue in issues:
            print(
                f"  {issue['severity'].upper()}  {issue['description']}",
                file=sys.stderr,
            )
            for item in issue.get("items", []):
                print(f"      {item['description']}", file=sys.stderr)
        raise


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_render_models(cad_source: Path, work: Path) -> None:
    """Cache verified models for the KiCad editor and the temporary board copy."""
    library = json.loads(
        (cad_source / "libraries/sources.json").read_text(encoding="utf-8")
    )
    cache = OUTPUT / "models"
    cache.mkdir(exist_ok=True)
    # Both boards use ${KIPRJMOD}/../output/models.
    render_models = work / "output/models"
    render_models.mkdir(parents=True)
    incoming = work / "new-models"
    incoming.mkdir()

    def install_model(model: Path) -> None:
        shutil.copyfile(model, render_models / model.name)
        # Publish each complete model atomically for the KiCad editor.
        model.replace(cache / model.name)

    for name, model in library["models"].items():
        require(Path(name).name == name, f"Expected a model filename, got {name}")
        cached = cache / name
        render_file = render_models / name
        if cached.is_file():
            shutil.copyfile(cached, render_file)
            if digest(render_file) == model["sha256"]:
                continue
        print(f"      Downloading {name}", flush=True)
        download = incoming / name
        try:
            with (
                urlopen(model["url"], timeout=60) as response,
                download.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream)
        except OSError as error:
            raise RuntimeError(
                f"Could not download 3D model {name}: {error}"
            ) from error
        require(
            digest(download) == model["sha256"],
            f"Downloaded model checksum mismatch: {name}",
        )
        install_model(download)

    # Use the project's locked CAD tools only for the populated 3D views.
    subprocess.run(
        [
            "uv",
            "run",
            "--no-active",
            "--locked",
            "--only-group",
            "cad",
            "python",
            ROOT / "tools/model_details.py",
            render_models,
            incoming,
        ],
        cwd=ROOT.parent,
        check=True,
    )
    for detail in incoming.iterdir():
        install_model(detail)


def write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def archive(folder: Path, target: Path) -> None:
    with ZipFile(target, "w", ZIP_DEFLATED) as output:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(folder))


def file_list(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def verify_gerbers(cam: Path) -> None:
    require(
        sorted(p.suffix[1:] for p in cam.iterdir()) == sorted(GERBERS),
        "Unexpected Gerber layer set",
    )
    for layer, function in GERBERS.items():
        plot = next(cam.glob("*." + layer)).read_text(encoding="utf-8")
        require(
            all(
                record in plot
                for record in (
                    "%TF.SameCoordinates,Original*%",
                    "%MOMM*%",
                    "%FSLAX46Y46*%",
                    f"%TF.FileFunction,{function}*%",
                )
            ),
            "Incorrect Gerber layer or origin: " + layer,
        )
    outline = next(cam.glob("*.gm1")).read_text(encoding="utf-8")
    edges = []
    previous = None
    for x, y, mode in re.findall(r"^X(-?\d+)Y(-?\d+)D0([12])\*$", outline, re.M):
        point = (int(x) / 1e6, int(y) / 1e6)
        if mode == "1":
            require(previous is not None, "Outline starts without a move")
            edges.append(frozenset((previous, point)))
        previous = point
    corners = [(100, -50), (170, -50), (170, -100), (100, -100)]
    require(
        len(edges) == 4
        and set(edges)
        == {frozenset((corners[i - 1], corner)) for i, corner in enumerate(corners)},
        "Incorrect v1.0 outline or plot origin",
    )


def export_fabrication(pcb: Path, cam: Path, fabrication: Path, run: Run) -> None:
    """Export and check the copper plots, drill files and electrical test netlist."""
    run(
        "pcb",
        "export",
        "gerbers",
        "--subtract-soldermask",
        "--layers",
        LAYERS,
        "--precision",
        "6",
        "-o",
        cam,
        pcb,
    )
    # The CAM order uses the stackup specified in the README.
    for job in cam.glob("*.gbrjob"):
        job.unlink()
    verify_gerbers(cam)
    run(
        "pcb",
        "export",
        "drill",
        "--excellon-separate-th",
        "--excellon-units",
        "mm",
        "--excellon-oval-format",
        "alternate",
        "--drill-origin",
        "absolute",
        "--excellon-zeros-format",
        "decimal",
        "-o",
        cam,
        pcb,
    )
    run("pcb", "export", "ipcd356", "-o", fabrication / f"{DIST_PREFIX}.d356", pcb)


def assembly_drawing(board: Board, work: Path, out: Path, run: Run) -> None:
    drawing = work / "assembly-drawing.kicad_pcb"
    board.write_assembly_view(drawing, BOARD, board.revision)
    run(
        "pcb",
        "export",
        "pdf",
        "--mode-single",
        "--layers",
        "F.Fab,Edge.Cuts",
        "--black-and-white",
        "--exclude-value",
        "--scale",
        "2",
        "--include-border-title",
        "-o",
        out,
        drawing,
    )


L3_REGIONS = {
    "V12": ("12 V", COPPER_COLOURS["In2.Cu"]),
    "V3V3": ("3.3 V", "#74479b"),
    "GND": ("GND", "#477484"),
}


def overlay_routes(svg: ET.Element, bottom: ET.Element) -> None:
    require(svg.get("viewBox") == bottom.get("viewBox"), "Routing plots are misaligned")
    x, y, width, height = svg.attrib["viewBox"].split()
    bounds = {"x": x, "y": y, "width": width, "height": height}
    top_shapes = shapes(svg)
    for node in top_shapes:
        svg.remove(node)

    defs = draw(svg, "defs")
    for name, colour, artwork in (
        ("l4", COPPER_COLOURS["B.Cu"], shapes(bottom)),
        ("l1", COPPER_COLOURS["F.Cu"], top_shapes),
    ):
        mask = draw(defs, "mask", id=name, maskUnits="userSpaceOnUse", **bounds)
        mask.extend(artwork)
        for node in mask.iter():
            if style := node.get("style"):
                # Clearances and drill marks are black in the luminance mask.
                node.set(
                    "style",
                    style.replace("#000000", "#ffffff").replace("#FFFFFF", "#000000"),
                )
        draw(svg, "rect", **bounds, fill=colour, mask=f"url(#{name})")


def style_copper_plot(
    path: Path,
    label: str,
    colour: str,
    show_pours: bool,
    revision: str,
    *,
    bottom: Path | None = None,
    zone_colours: Mapping[str, str] | None = None,
    outlines: Path | None = None,
) -> None:
    svg = ET.parse(path).getroot()
    ET.register_namespace("", SVG[1:-1])
    if bottom is not None:
        overlay_routes(svg, ET.parse(bottom).getroot())

    x, y, width, height = map(float, svg.attrib["viewBox"].split())
    left, top = x - 4, y - 12
    page_width, page_height = width + 8, height + 16
    svg.set("width", f"{page_width:g}mm")
    svg.set("height", f"{page_height:g}mm")
    svg.set("viewBox", f"{left:g} {top:g} {page_width:g} {page_height:g}")

    if bottom is None:
        zones = zone_colours or {}
        for element in svg.iter():
            path_data = element.get("d")
            ink = zones.get(path_data, colour) if path_data is not None else colour
            if style := element.get("style"):
                element.set(
                    "style", style.replace("#000000", ink).replace("#FFFFFF", PAPER)
                )
            elif path_data in zones:
                # KiCad's trace paths inherit their stroke from a group.
                element.set("stroke", ink)

    title = svg.find(SVG + "title")
    if title is None:
        title = ET.SubElement(svg, SVG + "title")
    title.text = f"{BOARD} · {label}"
    svg.insert(
        0,
        ET.Element(
            SVG + "rect",
            {
                "x": str(left),
                "y": str(top),
                "width": str(page_width),
                "height": str(page_height),
                "fill": PAPER,
            },
        ),
    )
    if outlines is not None:
        group = ET.Element(SVG + "g", {"opacity": "0.48"})
        svg.insert(1, group)
        append_artwork(group, ET.parse(outlines).getroot(), "#34465b")

    header = draw(svg, "g", font_family="sans-serif")
    text(header, x, y - 7, label, size=2.8, font_weight="bold")
    mode = "Filled copper" if show_pours else "Board pours hidden"
    text(
        header,
        x,
        y - 3.6,
        f"{BOARD} · {revision} · Top view · {mode}",
        size=1.55,
        colour="#475569",
    )
    offsets: tuple[int, ...]
    if zone_colours is not None:
        offsets = (30, 22, 14, 6)
        legend = (*L3_REGIONS.values(), ("Other", colour))
    elif bottom is not None:
        offsets, legend = (
            (23, 11),
            (("L1 Top", COPPER_COLOURS["F.Cu"]), ("L4 Bottom", COPPER_COLOURS["B.Cu"])),
        )
    else:
        offsets, legend = (), ()
        draw(
            header,
            "rect",
            x=x + width - 3,
            y=y - 9,
            width=3,
            height=3,
            rx=0.5,
            fill=colour,
        )
    for offset, (caption, hue) in zip(offsets, legend, strict=True):
        text(
            header,
            x + width - offset,
            y - 7,
            caption,
            size=1.65,
            colour=hue,
            font_weight="bold",
        )
    save(svg, path)


def plot_board_svg(
    source: Path, layer: str, plot: Path, run: Run, *, drills: str = "2"
) -> None:
    run(
        "pcb",
        "export",
        "svg",
        "--mode-single",
        "--layers",
        f"{layer},Edge.Cuts",
        "--fit-page-to-board",
        "--exclude-drawing-sheet",
        "--black-and-white",
        "--drill-shape-opt",
        drills,
        "-o",
        plot,
        source,
    )


def l3_copper_colours(
    board: Board, work: Path, complete: Path, run: Run
) -> dict[str, str]:
    def paths(file: Path) -> set[str]:
        return {p.attrib["d"] for p in ET.parse(file).iter(SVG + "path")}

    layer = "In2.Cu"
    baseline = work / "l3-lands.svg"
    region = work / "l3-region.kicad_pcb"
    board.write_layer_net_view(region, layer, None)
    plot_board_svg(region, layer, baseline, run)
    common = paths(baseline)
    zones = {}
    plotted = work / "l3-region.svg"
    for net, (_, colour) in L3_REGIONS.items():
        board.write_layer_net_view(region, layer, net)
        plot_board_svg(region, layer, plotted, run)
        for path in paths(plotted) - common:
            require(path not in zones, f"Ambiguous L3 copper on {net}")
            zones[path] = colour
    require(
        zones.keys() == paths(complete) - common,
        "L3 net colours do not cover the plotted pours and traces",
    )
    return zones


def pcb_views(
    board: Board,
    pcb: Path,
    work: Path,
    out: Path,
    cam: Path,
    capped_drills: AbstractSet[CappedDrill],
    assy: Path,
    panel_path: Path,
    run: Run,
) -> None:
    routing = work / "routing-view.kicad_pcb"
    board.write_routing_view(routing)

    outline_pcb = work / "component-outlines.kicad_pcb"
    board.write_outline_view(outline_pcb)
    fab = work / "component-outlines.svg"
    plot_board_svg(outline_pcb, "F.Fab,B.Fab", fab, run, drills="0")
    edges = board_edges(board)
    bounds = board_bounds(edges)

    plots = (
        (pcb, "F.Cu", "L1-top-copper.svg", "L1 · Top copper"),
        (pcb, "In1.Cu", "L2-ground.svg", "L2 · Ground"),
        (pcb, "In2.Cu", "L3-power.svg", "L3 · Power regions"),
        (pcb, "B.Cu", "L4-bottom-copper.svg", "L4 · Bottom copper"),
        (routing, "F.Cu", "top-routing.svg", "L1 · Top routing"),
        (routing, "B.Cu", "bottom-routing.svg", "L4 · Bottom routing"),
    )
    for source, layer, filename, _ in plots:
        plot_board_svg(source, layer, out / filename, run)
    overlay = out / "top-bottom-routing.svg"
    shutil.copyfile(out / "top-routing.svg", overlay)
    style_copper_plot(
        overlay,
        "Top and bottom routing",
        COPPER_COLOURS["F.Cu"],
        False,
        board.revision,
        bottom=out / "bottom-routing.svg",
        outlines=fab,
    )
    for source, layer, filename, label in plots:
        plot = out / filename
        if layer == "In2.Cu":
            zones = l3_copper_colours(board, work, plot, run)
            style_copper_plot(
                plot, label, "#526071", True, board.revision, zone_colours=zones
            )
        else:
            style_copper_plot(
                plot,
                label,
                COPPER_COLOURS[layer],
                source == pcb,
                board.revision,
                outlines=fab if source == routing else None,
            )

    panel_drawing(panel_path, board, bounds)
    component_reference(out, board, bounds, fab, BOARD, board.revision)
    drill_map(out, cam, capped_drills, edges, bounds, board)
    mask_and_paste(
        out,
        pcb,
        work,
        board,
        bounds,
        lambda source, layer, path: plot_board_svg(
            source, layer, path, run, drills="0"
        ),
    )
    usb_review(out, board, bounds, fab)
    probe_map(out, assy / "probe-points.csv", bounds, fab, board)


def render_assembly(pcb: Path, out: Path, run: Run) -> None:
    print("      Rendering assembly, top and underside views…", flush=True)
    lighting = (
        "--background",
        "opaque",
        "--floor",
        "--light-top",
        "0.66",
        "--light-side",
        "0.48",
        "--light-camera",
        "0.40",
    )
    transparent = ("--background", "transparent")
    for name, side, rotation, zoom, quality, options in (
        ("assembly", "top", "-34,-24,-27", "1.08", "high", lighting),
        ("top", "top", "0,0,0", "1.1", "basic", transparent),
        ("underside", "bottom", "0,0,0", "1.1", "basic", transparent),
    ):
        run(
            "pcb",
            "render",
            "--side",
            side,
            "--rotate",
            rotation,
            "--zoom",
            zoom,
            "--width",
            "1600",
            "--height",
            "1200",
            "--quality",
            quality,
            *options,
            "-o",
            out / f"3d-{name}.png",
            pcb,
        )


def build(
    work: Path, *, render_3d: bool = True, verbose: bool = False
) -> tuple[Path, Path]:
    cli = find_cli()
    env = kicad_environment(cli, work)

    def run(*args: str | Path, capture: bool = False) -> str | None:
        result = subprocess.run(
            [cli, *map(str, args)],
            env=env,
            text=True,
            errors="replace",
            stdout=subprocess.PIPE if capture or not verbose else None,
        )
        if result.stdout and (
            result.returncode
            or re.search(
                r"\b(?:warning|error|fatal)\s*:|^\s*(?:warning|error|fatal)\b",
                result.stdout,
                re.IGNORECASE | re.MULTILINE,
            )
        ):
            print(result.stdout.rstrip(), file=sys.stderr)
        result.check_returncode()
        return result.stdout

    output = run("version", capture=True)
    assert output is not None
    version = output.strip()
    major = re.match(r"(\d+)\.", version)
    require(major and int(major[1]) >= 10, "Use KiCad CLI 10 or newer for this board")
    print(f"{styled(BOARD, '1')}  |  KiCad {version}\n", flush=True)

    stage(1, "Check the schematic and PCB")
    # Refill a private copy so every export uses the same checked copper.
    cad_source = ROOT / "kicad"
    cad = work / "kicad"
    shutil.copytree(
        cad_source,
        cad,
        ignore=shutil.ignore_patterns(
            "*.kicad_prl",
            "*.lck",
            ".history",
            "#auto_saved_files#",
            "*-save.kicad_pcb",
            "*.kicad_pcb-bak",
            "*.kicad_sch-bak",
            "*-backups",
            "fp-info-cache",
            ".DS_Store",
            "_autosave-*",
        ),
    )
    source_cad = file_list(cad)
    pcb = cad / (BOARD + ".kicad_pcb")
    sch = cad / (BOARD + ".kicad_sch")
    dist, review, cam = work / "jlc", work / "review", work / "cam"
    assy, checks, fabrication = (
        review / "assembly",
        review / "checks",
        dist / "fabrication",
    )
    view = review / "view"
    fill_and_cap = fabrication / f"{DIST_PREFIX}-fill-and-cap.csv"
    for directory in (cam, assy, checks, fabrication, view):
        directory.mkdir(parents=True)

    check_design(run, "sch", "erc", checks / "erc.json", sch)
    print(f"      {styled('PASS', '32')}  Schematic electrical rules (ERC)", flush=True)
    check_design(
        run,
        "pcb",
        "drc",
        checks / "drc.json",
        pcb,
        "--refill-zones",
        "--save-board",
        "--schematic-parity",
        "--all-track-errors",
    )
    print(
        f"      {styled('PASS', '32')}  Board design rules and schematic match (DRC)",
        flush=True,
    )

    stage(2, "Export fabrication and assembly files")
    run("sch", "export", "netlist", "--format", "kicadxml", "-o", work / "net.xml", sch)
    export_fabrication(pcb, cam, fabrication, run)
    run(
        "pcb",
        "export",
        "pos",
        "--exclude-dnp",
        "--side",
        "front",
        "--units",
        "mm",
        "--format",
        "csv",
        "-o",
        work / "native-pos.csv",
        pcb,
    )
    board = Board(pcb)
    counts = assembly(
        board,
        work / "net.xml",
        work / "native-pos.csv",
        ROOT / "jlc-parts.csv",
        assy,
        bom_path=dist / f"{DIST_PREFIX}-BOM.csv",
        cpl_path=dist / f"{DIST_PREFIX}-CPL-mm.csv",
    )
    counts.update(geometry(board, cam, fill_and_cap, assy))
    counts["stencil_apertures"] = check_paste(board, next(cam.glob("*.gtp")))
    print(
        f"      {counts['SMT']} surface-mount parts, {counts['THT']} through-hole parts, "
        f"{counts['filled_and_capped']} filled and capped vias",
        flush=True,
    )

    stage(3, "Generate design review files")
    plots = work / "schematic-svg"
    for kind, dest in (("pdf", review / "schematic.pdf"), ("svg", plots)):
        run("sch", "export", kind, "--theme", "_builtin_default", "-o", dest, sch)
    assembly_drawing(board, work, assy / "top-assembly.pdf", run)
    capped_drills = read_capped_drills(fill_and_cap)
    pcb_views(
        board,
        pcb,
        work,
        view,
        cam,
        capped_drills,
        assy,
        dist / f"{DIST_PREFIX}-panel.jpg",
        run,
    )
    write_board_pages(review, board, sch, plots, capped_drills)
    if render_3d:
        prepare_render_models(cad_source, work)
        render_assembly(pcb, view, run)

    stage(4, "Verify the Gerber archive and record file checksums")
    gerbers = dist / f"{DIST_PREFIX}-Gerbers.zip"
    archive(cam, gerbers)
    with ZipFile(gerbers) as check:
        require(check.testzip() is None, "Gerber archive integrity check failed")

    sources = {
        (cad_source / k).relative_to(ROOT).as_posix(): v for k, v in source_cad.items()
    }
    for path in (
        ROOT / "build.py",
        ROOT / "jlc-parts.csv",
        ROOT / "README.md",
        *sorted((ROOT / "tools").glob("*.py")),
        *sorted((ROOT / "tools/explorer").glob("*")),
    ):
        if path.is_file():
            sources[path.relative_to(ROOT).as_posix()] = digest(path)
    manifest = {
        "board": BOARD,
        "version": board.revision,
        "python": python_version(),
        "status": "first article pending factory and bench approval",
        "kicad": version,
        "counts": counts,
        "source_sha256": sources,
        "fabrication_sha256": file_list(cam),
        "files_sha256": file_list(dist),
        "review_sha256": file_list(review),
    }
    write_json(review / "manifest.json", manifest)
    return dist, review


def publish(work: Path, outputs: Iterable[Path]) -> None:
    # Replace files in place so open output directories need not be renamed.
    lock = OUTPUT / ".publish-lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError("Another build is publishing manufacturing files") from error

    previous = None
    changed = []
    restore_errors = []
    try:
        # Keep backups outside work so even a failed rollback survives its cleanup.
        previous = Path(tempfile.mkdtemp(prefix=".previous-", dir=work.parent))
        incoming: dict[Path, Path] = {}
        existing: set[Path] = set()
        for output in outputs:
            destination = OUTPUT / output.name
            incoming.update(
                (destination / path.relative_to(output), path)
                for path in output.rglob("*")
                if path.is_file()
            )
            existing.update(path for path in destination.rglob("*") if path.is_file())

        # The manifest describes both trees; publish it only after their contents.
        manifest = OUTPUT / "review/manifest.json"
        for destination in sorted(
            incoming.keys() | existing, key=lambda path: (path == manifest, path)
        ):
            if destination in existing:
                backup = previous / destination.relative_to(OUTPUT)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(destination, backup)
            if destination in incoming:
                destination.parent.mkdir(parents=True, exist_ok=True)
                incoming[destination].replace(destination)
            else:
                destination.unlink()  # Remove stale outputs, including old 3D renders.
            changed.append(destination)
    except BaseException as error:
        for destination in reversed(changed):
            assert previous is not None
            backup = previous / destination.relative_to(OUTPUT)
            try:
                if backup.exists():
                    backup.replace(destination)
                else:
                    destination.unlink(missing_ok=True)
            except OSError as restore_error:
                restore_errors.append(str(restore_error))
        if restore_errors:
            raise RuntimeError(
                f"Could not restore all previous output files: {'; '.join(restore_errors)}. "
                f"Recovery copies are in {previous}."
            ) from error
        if isinstance(error, PermissionError):
            raise RuntimeError(
                f"Close any application using {error.filename2 or error.filename or 'the output files'} "
                "and rerun make pcb-build. Previous output files were restored."
            ) from error
        raise
    finally:
        try:
            if previous is not None and not restore_errors:
                shutil.rmtree(previous)
        finally:
            lock.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="show all KiCad output")
    parser.add_argument(
        "--3d",
        dest="render_3d",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="render the populated board by default, downloading missing models as needed",
    )
    args = parser.parse_args()
    start = perf_counter()
    try:
        OUTPUT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".build-", dir=OUTPUT) as temp:
            work = Path(temp)
            outputs = build(work, render_3d=args.render_3d, verbose=args.verbose)
            stage(5, "Publish the build outputs")
            publish(work, outputs)
    except subprocess.CalledProcessError as error:
        operation = " ".join(arg for arg in error.cmd[1:4] if not arg.startswith("-"))
        raise SystemExit(
            f"Build failed. {Path(error.cmd[0]).stem} {operation} exited with status {error.returncode}."
        ) from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Build failed. {error}") from None

    print(f"\n{styled('BUILD COMPLETE', '1;32')}  {perf_counter() - start:.1f} s")
    print(f"Files in {OUTPUT}")
    for path, description in (
        ("jlc/", "JLCPCB order files"),
        ("review/", "Schematic, assembly drawings and inspection views"),
        ("review/schematic.html", "All schematic sheets"),
        (
            "review/pcb-routing.en.html",
            "Top and bottom copper with component references",
        ),
        (
            "review/pcb-routing.zh.html",
            "PCB routing and parts list in Simplified Chinese",
        ),
        ("review/checks/", "KiCad check reports"),
        ("review/manifest.json", "Build details and file checksums"),
    ):
        print(f"  {path:<21} {description}")
    if args.render_3d:
        print(f"  {'review/view/':<21} 3D assembly, top and underside images")


if __name__ == "__main__":
    main()
