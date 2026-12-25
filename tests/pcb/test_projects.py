"""Project selection and isolation in the shared PCB build."""

import re
import sys
from collections import Counter
from pathlib import Path

import pytest
from sexpdata import Symbol

from pcb import build
from pcb.tools.board_data import THERMAL_DRILL_MM, fitted_parts, read_catalog, require
from pcb.tools.kicad_board import Board, children, point_value, read_kicad, values


@pytest.mark.parametrize(
    "name,controller,thermal_counts",
    [
        ("PCW-MC-01", "C701344", {"U3": 12, "U9": 16, "U10": 16}),
        ("PCW-MC-R5", "C39731285", {"U3": 9, "U8": 16, "U9": 16}),
    ],
)
def test_project_pairs_layout_with_its_own_parts_and_drills(
    name, controller, thermal_counts, load_board
):
    root = build.ROOT / name
    project = root / "kicad" / name
    for suffix in (".kicad_pro", ".kicad_dru", ".kicad_sch"):
        assert project.with_suffix(suffix).is_file()
    board = load_board(name)
    assert board.name == name
    catalog = read_catalog(root / "jlc-parts.csv")
    fitted = fitted_parts(board)
    assert fitted["U3"].fields["LCSC"] == controller
    assert {part.fields["LCSC"] for part in fitted.values()} == catalog.keys()
    drills = Counter(
        part.ref
        for part in board.footprints
        for pad in part.pads
        if pad.drill[0] == THERMAL_DRILL_MM
    )
    assert drills == thermal_counts


def test_shared_parts_use_the_same_placement_convention(pcb_catalog):
    r5 = read_catalog(build.ROOT / "PCW-MC-R5/jlc-parts.csv")
    fields = (
        "MPN",
        "Package",
        "From pad",
        "To pad",
        "Catalog axis CCW deg",
        "CPL offset X mm",
        "CPL offset Y mm",
    )
    for code in pcb_catalog.keys() & r5.keys():
        for field in fields:
            assert pcb_catalog[code][field] == r5[code][field], (code, field)


@pytest.mark.parametrize("project", build.BOARDS)
def test_footprints_are_project_local(project, load_board):
    cad = build.ROOT / project / "kicad"
    (library,) = children(read_kicad(cad / "fp-lib-table"), "lib")
    assert values(library, "name") == ["Physiclaw"]
    assert values(library, "uri") == ["${KIPRJMOD}/libraries/Physiclaw.pretty"]
    folder = cad / "libraries/Physiclaw.pretty"
    available = {
        f"Physiclaw:{p.stem}" for p in folder.glob("*.kicad_mod") if p.is_file()
    }
    assert {part.land for part in load_board(project).footprints} <= available


@pytest.mark.parametrize("board", [None, *build.BOARDS])
def test_check_uses_private_copy_and_never_publishes(tmp_path, monkeypatch, board):
    projects = [board] if board else list(build.BOARDS)
    for project in projects:
        previous = tmp_path / project / "output/jlc/order.zip"
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"existing order")
    calls = []

    def check(work: Path, *, project, check_only, render_3d, verbose):
        assert work.parent == tmp_path / project / "output"
        assert check_only
        calls.append(project)
        return ()

    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "build", check)
    monkeypatch.setattr(
        build,
        "publish",
        lambda *args, **kwargs: pytest.fail("published during --check"),
    )
    args = ["--board", board] if board else []
    monkeypatch.setattr(sys, "argv", ["pcb/build.py", "--check", *args])
    build.main()
    assert calls == projects
    for project in projects:
        output = tmp_path / project / "output"
        assert (output / "jlc/order.zip").read_bytes() == b"existing order"
        assert not list(output.glob(".build-*"))
    assert {p.name for p in tmp_path.glob("PCW-MC-*")} == set(projects)


def test_unknown_board_does_not_create_output(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build.py", "--board", "PCW-MC-05"])
    before = set(tmp_path.iterdir())
    with pytest.raises(SystemExit) as error:
        build.main()
    assert error.value.code == 2
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("project", build.BOARDS)
def test_schematic_references(project, load_board):
    root = build.ROOT / project / "kicad"
    board = load_board(project)
    probes = {part.ref for part in board.footprints if part.ref.startswith("TP")}

    def reference(node):
        return next(p[2] for p in children(node, "property") if p[1] == "Reference")

    # The last path segment identifies the symbol, even after reannotation.
    footprints = {}
    for node in children(board.tree, "footprint"):
        if path := values(node, "path", []):
            ref = reference(node)
            assert ref not in footprints, ref
            footprints[ref] = path[0].rsplit("/", 1)[-1]

    symbols = {}
    for sheet in root.rglob("*.kicad_sch"):
        tree = read_kicad(sheet)
        for symbol in children(tree, "symbol"):
            if values(symbol, "on_board") == [Symbol("yes")]:
                ref = reference(symbol)
                assert ref not in symbols, (sheet, ref)
                symbols[ref] = values(symbol, "uuid")[0]
                # KiCad also stores the annotated name in each project instance.
                instance_refs = [
                    values(path, "reference")[0]
                    for instance in children(values(symbol, "instances"), "project")
                    for path in children(instance, "path")
                ]
                assert set(instance_refs) == {ref}, (sheet, ref, instance_refs)
        for note in children(tree, "text"):
            for target in re.findall(r"\$\{([^}]+):REFERENCE\}", note[1]):
                assert target in footprints.values(), (sheet, note[1])
            # Test points are PCB-only and have no schematic symbol to link.
            # Ignore model suffixes such as ESP32-C3 and PCW-MC-R5.
            for ref in re.findall(r"(?<![\w-])(?:[CDFJLQRUY]|SW|TP)\d+\b", note[1]):
                assert ref in probes, (sheet, ref)
    assert symbols == footprints


@pytest.mark.parametrize("project", build.BOARDS)
def test_via_clearances_and_inner_layers(project, load_board):
    board = load_board(project)
    check_via_clearances(board)
    check_inner_layers(board)


def check_via_clearances(board: Board) -> None:
    """Catch same-net via holes that can wick solder even on a DRC-clean board."""
    (setup,) = children(board.tree, "setup")
    default = values(setup, "pad_to_mask_clearance", [0])
    lands = []
    for part, footprint in zip(
        board.footprints, children(board.tree, "footprint"), strict=True
    ):
        margin = values(footprint, "solder_mask_margin", default)
        for pad, node in zip(part.pads, children(footprint, "pad"), strict=True):
            if pad.kind == "smd" and (pad.on_layer("F.Cu") or pad.on_layer("B.Cu")):
                (expansion,) = values(node, "solder_mask_margin", margin)
                lands.append((part.ref, pad, max(0, expansion)))
    conflicts = []
    # Filled thermal holes are footprint pads, separate from routed vias.
    for via in children(board.tree, "via"):
        at = point_value(via, "at")
        (net,) = values(via, "net")
        (size,) = values(via, "size")
        (drill,) = values(via, "drill")
        for ref, pad, expansion in lands:
            gap = pad.edge_distance(at)
            drill_gap = gap - drill / 2 - expansion
            minimum = 0.25 if ref == "F1" else 0.125
            if gap <= size / 2 + 1e-6 or drill_gap < minimum - 1e-6:
                conflicts.append(
                    f"Via {net} at {at} too close to {ref}.{pad.number} "
                    f"(land gap {gap - size / 2:.3f} mm, drill to opening {drill_gap:.3f} mm)"
                )
    require(not conflicts, "\n".join(conflicts))


def check_inner_layers(board: Board) -> None:
    require(not children(board.tree, "arc"), "Arc length measurement needed")
    rails = {"V12", "V3V3", "GND"}
    filled = set()
    for zone in children(board.tree, "zone"):
        for polygon in children(zone, "filled_polygon"):
            if values(polygon, "layer") == ["In2.Cu"]:
                filled.add(values(zone, "net")[0])
    require(
        filled == rails,
        f"L3 must contain only the supply and ground pours, found {filled}",
    )
    for trace in children(board.tree, "segment"):
        (layer,) = values(trace, "layer")
        if layer == "In2.Cu":
            (net,) = values(trace, "net")
            require(net in rails, f"Signal {net} is not allowed on L3")
        require(layer != "In1.Cu", "Keep layer 2 clear for the ground plane")


@pytest.mark.parametrize(
    "project, inset, ring", [("PCW-MC-01", 4.0, 0.15), ("PCW-MC-R5", 3.75, 0.20)]
)
def test_dimensions_and_shell_slots(project, inset, ring, load_board):
    board = load_board(project)
    width, height = build.BOARDS[project][0], 50
    outline = [
        item
        for item in board.tree[1:]
        if isinstance(item, list) and values(item, "layer", []) == ["Edge.Cuts"]
    ]
    require(
        len(outline) == 4 and all(str(t[0]) == "gr_line" for t in outline),
        "Expected four straight edges",
    )
    edges = [
        frozenset(tuple(values(line, end)) for end in ("start", "end"))
        for line in outline
    ]
    x = min(p[0] for edge in edges for p in edge)
    y = min(p[1] for edge in edges for p in edge)
    corners = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    require(
        set(edges) == {frozenset((corners[i - 1], p)) for i, p in enumerate(corners)},
        f"Expected a {width} × {height} mm rectangular board",
    )
    holes = [
        pad
        for part in board.footprints
        if part.ref in {"H1", "H2", "H3", "H4"}
        for pad in part.pads
    ]
    require(
        len(holes) == 4
        and all(p.drill == (3.2, 3.2) and not p.net for p in holes)
        and {p.xy for p in holes}
        == {
            (x + dx, y + dy)
            for dx in (inset, width - inset)
            for dy in (inset, height - inset)
        },
        f"Expected four isolated 3.2 mm holes inset {inset} mm from the edges",
    )
    # The projects use different annular rings on the USB shell slots.
    shell = [
        pad
        for part in board.footprints
        if part.ref == "J1"
        for pad in part.pads
        if pad.number == "SH"
    ]
    require(
        len(shell) == 4
        and all(
            pad.kind == "thru_hole"
            and pad.shape == "oval"
            and min(s - d for s, d in zip(pad.size, pad.drill, strict=True))
            >= 2 * ring - 1e-6
            for pad in shell
        ),
        f"Keep a {ring:.2f} mm copper ring around all four J1 shell slots",
    )


@pytest.mark.parametrize("project", build.BOARDS)
def test_manufacturing_geometry(project, load_board):
    pytest.importorskip("shapely", reason="Use make pcb-check for the CAD dependencies")
    from tests.pcb.jlc import check_process

    check_process(load_board(project), build.ROOT / project / "jlc-parts.csv")


def test_accepted_mc01_spacing_cannot_shrink():
    pytest.importorskip("shapely", reason="Use make pcb-check for the CAD dependencies")
    from tests.pcb.jlc import check_spacing

    root = build.ROOT / "PCW-MC-01"
    board = Board(root / "kicad/PCW-MC-01.kicad_pcb")
    resistor = next(part for part in board.footprints if part.ref == "R13")
    x, y = resistor.xy
    resistor.xy = x - 0.01, y
    for pad in resistor.pads:
        x, y = pad.xy
        pad.xy = x - 0.01, y
    with pytest.raises(ValueError, match="R13 to U4"):
        check_spacing(board, root / "jlc-parts.csv")
