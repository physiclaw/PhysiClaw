"""Post-build checks on freshly generated single-board orders."""

import csv
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from zipfile import ZipFile

import pytest
from PIL import Image

from pcb import build, bundle
from pcb.tools.board_data import fitted_parts, schematic_parts
from pcb.tools.kicad_cli import KiCad, digest

pytestmark = pytest.mark.skipif(
    "EXPECTED_KICAD" not in os.environ,
    reason="Run on fresh build outputs with EXPECTED_KICAD set",
)


@pytest.mark.parametrize("name", build.BOARDS)
def test_review_paths(name):
    output = build.ROOT / name / "output"
    review = output / "review"
    assert not (output / "erc.json").exists()
    assert not (output / "drc.json").exists()
    expected = {
        *bundle.DESIGN_FILES,
        "manifest.json",
        "checks/erc.json",
        "checks/drc.json",
        "assembly/assembly.csv",
        "assembly/placement-review.csv",
        "assembly/probe-points.csv",
        "assembly/purchase.csv",
        "assembly/tht-bom.csv",
        "assembly/top-assembly.pdf",
        "view/L1-top-copper.svg",
        "view/L2-ground.svg",
        "view/L3-power.svg",
        "view/L4-bottom-copper.svg",
        "view/bottom-routing.svg",
        "view/component-reference.svg",
        "view/drill-and-slot-map.svg",
        "view/mask-and-paste.svg",
        "view/probe-map.svg",
        "view/routing-reference.png",
        "view/routing-reference.svg",
        "view/top-bottom-routing.svg",
        "view/top-routing.svg",
        "view/usb-routing.svg",
    }
    files = {p.relative_to(review).as_posix() for p in review.rglob("*") if p.is_file()}
    # A single board may have been rebuilt with --no-3d.
    if files.intersection(build.RENDER_FILES):
        expected.update(build.RENDER_FILES)
    assert files == expected


@pytest.mark.parametrize("name", build.BOARDS)
def test_review_designators(name, load_board):
    board = load_board(name)
    review = build.ROOT / name / "output/review"
    parts = fitted_parts(board)
    probes = {f.ref: f for f in board.footprints if f.ref.startswith("TP")}

    def rows(filename):
        with (review / "assembly" / filename).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    tht = {ref for ref, part in parts.items() if "through_hole" in part.attributes}
    for filename, column, expected_refs in (
        ("assembly.csv", "Reference", parts.keys()),
        ("purchase.csv", "Designators", parts.keys()),
        ("placement-review.csv", "Designator", parts.keys()),
        ("tht-bom.csv", "Designator", tht),
    ):
        listed = []
        for row in rows(filename):
            refs = row[column].split(",")
            assert len(refs) == int(row.get("Quantity", 1))
            code = row["LCSC"] if "LCSC" in row else row["嘉立创元件编号"]
            for ref in refs:
                assert code == parts[ref].fields["LCSC"], (filename, ref)
            listed.extend(refs)
        assert Counter(listed) == Counter(expected_refs), filename

    schematic = (review / "schematic.html").read_text(encoding="utf-8")
    assert (
        set(re.findall(r'href="pcb-routing\.en\.html#([^"]+)"', schematic))
        == parts.keys()
    )
    for language in ("en", "zh"):
        page = (review / f"pcb-routing.{language}.html").read_text(encoding="utf-8")
        links = re.findall(r'<a id="bom-([^"]+)" href="#\1">\1</a>', page)
        assert Counter(links) == Counter(parts.keys()), language
        hits = re.findall(r'<a id="([^"]+)" href="#\1" [^>]*class="part-hit"', page)
        assert Counter(hits) == Counter(parts.keys() | probes.keys()), language

    points = rows("probe-points.csv")
    assert Counter(row["Reference"] for row in points) == Counter(probes.keys())
    for row in points:
        probe = probes[row["Reference"]]
        assert row["Net"] == probe.pads[0].net
        assert (float(row["CAD_X_mm"]), float(row["CAD_Y_down_mm"])) == probe.xy

    for filename, expected in (
        ("component-reference.svg", parts),
        ("probe-map.svg", probes),
    ):
        labels = ET.parse(review / "view" / filename).findall(".//*[@data-label]")
        assert Counter(g.get("data-label") for g in labels) == Counter(expected.keys())
        for group in labels:
            assert group.findtext("{*}text") == group.attrib["data-label"]
    overlay = ET.parse(review / "view/routing-reference.svg")
    labels = overlay.findall(".//*[@data-designator]")
    assert Counter(t.text for t in labels) == Counter(f.ref for f in board.footprints)
    assert all(t.text == t.attrib["data-designator"] for t in labels)


@pytest.mark.parametrize("name", build.BOARDS)
def test_order(name, tmp_path, load_board):
    from tests.pcb.copper import (
        check_connectivity,
        check_s3_process,
        check_surface_process,
        read_plots,
    )
    from tests.pcb.jlc import check_order
    from tests.pcb.power import analyse
    from tests.pcb.r5_planes import check_planes

    root = build.ROOT / name
    cad = root / "kicad"
    board = load_board(name)
    order = root / "output/jlc"
    review = root / "output/review"
    manifest = json.loads((review / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["board"] == board.name == name
    assert manifest["version"] == board.revision
    assert manifest["kicad"] == os.environ["EXPECTED_KICAD"]
    assert {
        "../build.py",
        "jlc-parts.csv",
        f"kicad/{name}.kicad_pcb",
        f"kicad/{name}.kicad_sch",
        f"kicad/{name}.kicad_pro",
        f"kicad/{name}.kicad_dru",
    } <= manifest["source_sha256"].keys()
    for source, expected in manifest["source_sha256"].items():
        assert digest(root / source) == expected

    erc = json.loads((review / "checks/erc.json").read_text(encoding="utf-8"))
    drc = json.loads((review / "checks/drc.json").read_text(encoding="utf-8"))
    assert erc["kicad_version"] == drc["kicad_version"] == manifest["kicad"]
    assert erc["source"] == f"{name}.kicad_sch"
    assert drc["source"] == f"{name}.kicad_pcb"
    assert erc["sheets"] and all(not s["violations"] for s in erc["sheets"])
    assert (
        drc["violations"] == drc["unconnected_items"] == drc["schematic_parity"] == []
    )

    files = build.file_list(review)
    del files["manifest.json"]
    assert files == manifest["review_sha256"]
    with Image.open(review / "view/routing-reference.png") as image:
        assert image.format == "PNG" and image.width == 4096
        image.verify()

    prefix = f"PHYSICLAW-{name}"
    order_files = build.file_list(order)
    assert order_files == manifest["files_sha256"]
    assert order_files.keys() == {
        f"{prefix}-BOM.csv",
        f"{prefix}-CPL-mm.csv",
        f"{prefix}-Gerbers.zip",
        f"{prefix}-panel.jpg",
        f"fabrication/{prefix}-fill-and-cap.csv",
        f"fabrication/{prefix}.d356",
    }

    archive = order / f"{prefix}-Gerbers.zip"
    cam = tmp_path / "cam"
    with ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(manifest["fabrication_sha256"])
        z.extractall(cam)
    assert build.file_list(cam) == manifest["fabrication_sha256"]
    plots = read_plots(cam)
    check_order(board, cam, root, plots)
    netlist = tmp_path / "net.xml"
    run = KiCad(tmp_path, verbose=False)
    run.export(cad / f"{name}.kicad_sch", "netlist", netlist, "--format", "kicadxml")
    # Interchanging two 10 kΩ resistors is invisible to a BOM comparison.
    tree = ET.parse(netlist)
    resistors = tree.findall("./components/comp[value='10k']")
    first, second = resistors[:2]
    first.attrib["ref"], second.attrib["ref"] = (
        second.attrib["ref"],
        first.attrib["ref"],
    )
    swapped = tmp_path / "swapped.xml"
    tree.write(swapped)
    with pytest.raises(ValueError, match="different schematic symbol"):
        schematic_parts(board, swapped)
    stitches = check_planes(board) if name == "PCW-MC-R5" else None
    if name == "PCW-MC-S3":
        check_s3_process(cam, plots)
    elif name in {"PCW-MC-C3", "PCW-MC-R5"}:
        check_surface_process(cam, plots)
    nets = check_connectivity(
        board, netlist, cam, plots, tmp_path / "nets.csv", stitches
    )
    assert nets["routed_vias"] == len(board.vias)
    power = analyse(board, plots, tmp_path)
    for net in ("V12", "V3V3"):
        rail = power[net]
        assert 0 < rail["nominal_max_drop_mV"] < rail["stress_max_drop_mV"]
        assert 0 < rail["nominal_max_barrel_A"] <= rail["stress_max_barrel_A"]
    if name == "PCW-MC-R5":
        # Rounded regression limits for the 0.07 mm DC mesh at 80 °C.
        # The original R5 peaks were 33.19 mV at 3 A and 9.96 mV at 1 A.
        assert power["V12"]["stress_max_drop_mV"] <= 34
        assert power["V3V3"]["stress_max_drop_mV"] <= 10.5
    print(name, nets, power)
