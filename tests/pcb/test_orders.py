"""Post-build checks on the two freshly generated single-board orders."""

import json
import os
from zipfile import ZipFile

import pytest

from pcb import build
from pcb.tools.kicad_cli import KiCad, digest

pytestmark = pytest.mark.skipif(
    "EXPECTED_KICAD" not in os.environ,
    reason="Run on both fresh build outputs with EXPECTED_KICAD set",
)


def test_review_paths():
    paths = {}
    for name in build.BOARDS:
        output = build.ROOT / name / "output"
        review = output / "review"
        paths[name] = {p.relative_to(review) for p in review.rglob("*") if p.is_file()}
        assert not (output / "erc.json").exists()
        assert not (output / "drc.json").exists()
    assert paths["PCW-MC-01"] == paths["PCW-MC-R5"]
    assert len(paths["PCW-MC-01"]) == 28


@pytest.mark.parametrize("name", build.BOARDS)
def test_order(name, tmp_path, load_board):
    from tests.pcb.copper import check_connectivity, read_plots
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

    prefix = f"PHYSICLAW-{name}"
    order_files = build.file_list(order)
    assert order_files == manifest["files_sha256"]
    assert len(order_files) == 6
    assert f"{prefix}-panel.jpg" in order_files

    archive = order / f"{prefix}-Gerbers.zip"
    cam = tmp_path / "cam"
    with ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(manifest["fabrication_sha256"])
        z.extractall(cam)
    assert build.file_list(cam) == manifest["fabrication_sha256"]
    check_order(board, cam, root)
    netlist = tmp_path / "net.xml"
    run = KiCad(tmp_path, verbose=False)
    run.export(cad / f"{name}.kicad_sch", "netlist", netlist, "--format", "kicadxml")
    stitches = check_planes(board) if name == "PCW-MC-R5" else None
    plots = read_plots(cam)
    nets = check_connectivity(
        board, netlist, cam, plots, tmp_path / "nets.csv", stitches
    )
    assert nets["routed_vias"] == len(board.vias)
    power = analyse(board, plots, tmp_path)
    for net in ("V12", "V3V3"):
        rail = power[net]
        assert 0 < rail["nominal_max_drop_mV"] < rail["stress_max_drop_mV"]
        assert 0 < rail["nominal_max_barrel_A"] <= rail["stress_max_barrel_A"]
    print(name, nets, power)
