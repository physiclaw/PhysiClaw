"""Shared PCB drawings, review views and populated 3D models."""

import json
import shutil
import subprocess
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from pcb.tools.board_data import CappedDrill, jlc_prefix, require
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
from pcb.tools.kicad_cli import KiCad, digest
from pcb.tools.routing_reference import write_routing_reference


def prepare_render_models(cad_source: Path, work: Path) -> None:
    """Cache verified models for the KiCad editor and the temporary board copy."""
    library = json.loads(
        (cad_source / "libraries/sources.json").read_text(encoding="utf-8")
    )
    cache = work.parent / "models"
    cache.mkdir(exist_ok=True)
    # The projects use ${KIPRJMOD}/../output/models.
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
            Path(__file__).with_name("model_details.py"),
            render_models,
            incoming,
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
    for detail in incoming.iterdir():
        install_model(detail)


def assembly_drawing(
    board: Board, work: Path, out: Path, run: KiCad, name: str
) -> None:
    drawing = work / "assembly-drawing.kicad_pcb"
    board.write_assembly_view(drawing, name, board.revision)
    run.export(
        drawing,
        "pdf",
        out,
        "--mode-single",
        "--layers",
        "F.Fab,Edge.Cuts",
        "--black-and-white",
        "--exclude-value",
        "--scale",
        "2",
        "--include-border-title",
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
    board: Board,
    path: Path,
    label: str,
    colour: str,
    show_pours: bool,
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
    extra = 4 if width < 60 and (bottom or zone_colours) else 0
    left, top = x - 4, y - 12 - extra
    page_width, page_height = width + 8, height + 16 + extra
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
    title.text = f"{board.name} · {label}"
    draw(
        svg,
        "rect",
        behind=True,
        x=left,
        y=top,
        width=page_width,
        height=page_height,
        fill=PAPER,
    )
    if outlines is not None:
        group = ET.Element(SVG + "g", {"opacity": "0.48"})
        svg.insert(1, group)
        append_artwork(group, ET.parse(outlines).getroot(), "#34465b")

    header = draw(svg, "g", font_family="sans-serif")
    text(header, x, y - 7 - extra, label, size=2.8, font_weight="bold")
    mode = "Filled copper" if show_pours else "Board pours hidden"
    text(
        header,
        x,
        y - 3.6 - extra,
        f"{board.name} · {board.revision} · Top view · {mode}",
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
            y - 7 + extra,
            caption,
            size=1.65,
            colour=hue,
            font_weight="bold",
        )
    save(svg, path)


def plot_board_svg(
    source: Path, layer: str, plot: Path, run: KiCad, *, drills: str = "2"
) -> None:
    run.export(
        source,
        "svg",
        plot,
        "--mode-single",
        "--layers",
        f"{layer},Edge.Cuts",
        "--fit-page-to-board",
        "--exclude-drawing-sheet",
        "--black-and-white",
        "--drill-shape-opt",
        drills,
    )


def l3_copper_colours(
    board: Board, work: Path, complete: Path, run: KiCad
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
    capped_drills: AbstractSet[CappedDrill],
    run: KiCad,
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
        board,
        overlay,
        "Top and bottom routing",
        COPPER_COLOURS["F.Cu"],
        False,
        bottom=out / "bottom-routing.svg",
        outlines=fab,
    )
    for source, layer, filename, label in plots:
        plot = out / filename
        zones = l3_copper_colours(board, work, plot, run) if layer == "In2.Cu" else None
        style_copper_plot(
            board,
            plot,
            label,
            "#526071" if zones is not None else COPPER_COLOURS[layer],
            source == pcb,
            zone_colours=zones,
            outlines=fab if source == routing else None,
        )

    panel_drawing(work / "jlc" / f"{jlc_prefix(pcb)}-panel.jpg", board, bounds)
    component_reference(out, board, bounds, fab)
    drill_map(out, work / "cam", capped_drills, edges, bounds, board)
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
    probe_map(out, work / "review/assembly/probe-points.csv", bounds, fab, board)


def render_assembly(pcb: Path, out: Path, run: KiCad) -> None:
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
    # Leave room for overhanging connectors on the square board.
    square = pcb.stem in {"PCW-MC-C3", "PCW-MC-R5"}
    assembly_zoom, flat_zoom = ("0.84", "0.88") if square else ("1.08", "1.1")
    if pcb.stem == "PCW-MC-C3":
        flat_zoom = "0.79"  # The antenna extends 5.4 mm past the top edge.
    assembly_height, flat_height = ("1280", "1600") if square else ("1200", "1200")
    transparent = ("--background", "transparent")
    for name, side, rotation, zoom, height, quality, options in (
        (
            "assembly",
            "top",
            "-34,-24,-27",
            assembly_zoom,
            assembly_height,
            "high",
            lighting,
        ),
        ("top", "top", "0,0,0", flat_zoom, flat_height, "basic", transparent),
        ("underside", "bottom", "0,0,0", flat_zoom, flat_height, "basic", transparent),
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
            height,
            "--quality",
            quality,
            *options,
            "-o",
            out / f"3d-{name}.png",
            pcb,
        )


def write_views(
    board: Board,
    root: Path,
    work: Path,
    run: KiCad,
    capped: set[CappedDrill],
    *,
    render_3d: bool,
    cached_images: dict[str, bytes] | None = None,
) -> None:
    review = work / "review"
    view = review / "view"
    view.mkdir()
    pcb = work / "kicad" / f"{root.name}.kicad_pcb"
    sch = pcb.with_suffix(".kicad_sch")
    plots = work / "schematic-svg"
    run.export(sch, "svg", plots, "--theme", "_builtin_default")
    assembly_drawing(board, work, review / "assembly/top-assembly.pdf", run, root.name)
    pcb_views(board, pcb, work, view, capped, run)
    write_routing_reference(view, board)
    write_board_pages(review, board, sch, plots, capped)
    if not render_3d:
        return
    # The KiCad editor needs the verified STEP files even on a cache hit.
    prepare_render_models(root / "kicad", work)
    if cached_images:
        for name, data in cached_images.items():
            (review / name).write_bytes(data)
        print("      Reused verified assembly, top and underside views", flush=True)
    else:
        render_assembly(pcb, view, run)
