"""Check release packaging with small local outputs, independent of KiCad."""

import json
import os
import shutil
import subprocess
from hashlib import sha256
from time import localtime
from zipfile import ZipFile

import pytest

from pcb import build, bundle
from tests.timing_helpers import PROCESS_TIMEOUT

# ZIP timestamps round down to the nearest even second.
ZIP_TIME = (2026, 12, 30, 14, 37, 6)


@pytest.fixture
def builds(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "pcb"
    monkeypatch.setattr(bundle, "ROOT", root)
    monkeypatch.setattr(bundle, "localtime", lambda: (2026, 12, 30, 14, 37, 7))
    for board in build.BOARDS:
        output = root / board / "output"
        cad = root / board / "kicad"
        cad.mkdir(parents=True)
        (cad / f"{board}.kicad_pcb").write_bytes(b"source")
        jlc = output / "jlc"
        review = output / "review"
        jlc.mkdir(parents=True)
        prefix = f"PHYSICLAW-{board}"
        with ZipFile(jlc / f"{prefix}-Gerbers.zip", "w") as archive:
            archive.writestr("sk.gbr", b"vias")
        for suffix in ("BOM.csv", "CPL-mm.csv", "panel.jpg"):
            (jlc / f"{prefix}-{suffix}").write_bytes(b"order")
        (jlc / "fabrication").mkdir()
        (jlc / "fabrication" / f"{prefix}.d356").write_bytes(b"netlist")
        for name in (*bundle.DESIGN_FILES, "checks/drc.json", "view/3d-top.png"):
            (review / name).parent.mkdir(parents=True, exist_ok=True)
            (review / name).write_bytes(name.encode())
        manifest = {
            "board": board,
            "source_sha256": {
                f"kicad/{board}.kicad_pcb": sha256(b"source").hexdigest()
            },
            "fabrication_sha256": {"sk.gbr": sha256(b"vias").hexdigest()},
            "files_sha256": build.file_list(jlc),
            "review_sha256": build.file_list(review),
        }
        (review / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_only_order_and_design_files(builds):
    first = builds / "PCW-MC-01"
    (first / "output/jlc/extra.zip").write_bytes(b"extra")
    (first / "output/review/old.html").write_bytes(b"old")
    destination = builds.parent / "release-bundle/pcb"
    destination.mkdir(parents=True)
    (destination / "unrelated.zip").write_bytes(b"unrelated")

    bundle.main()
    assert (destination / "unrelated.zip").read_bytes() == b"unrelated"
    for board in build.BOARDS:
        output = builds / board / "output"
        prefix = f"jlc/PHYSICLAW-{board}"
        expected = {
            f"{prefix}-Gerbers.zip",
            f"{prefix}-BOM.csv",
            f"{prefix}-CPL-mm.csv",
            f"{prefix}-panel.jpg",
            "design/schematic.html",
            "design/schematic.pdf",
            "design/pcb-routing.en.html",
            "design/pcb-routing.zh.html",
        }
        with ZipFile(destination / f"{board}.zip") as archive:
            assert archive.namelist() == sorted(expected)
            assert {info.date_time for info in archive.infolist()} == {ZIP_TIME}
            for name in expected:
                source = output / name.replace("design/", "review/")
                assert archive.read(name) == source.read_bytes()


def test_system_extractor_preserves_pack_time(builds):
    if os.name == "nt":
        command = [
            shutil.which("pwsh") or "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Expand-Archive -LiteralPath PCW-MC-01.zip -DestinationPath unpacked -ErrorAction Stop",
        ]
    elif shutil.which("unzip"):
        version = subprocess.run(
            ["unzip", "-v"], capture_output=True, timeout=PROCESS_TIMEOUT
        )
        if b"Info-ZIP" not in version.stdout:
            pytest.skip("requires Info-ZIP to restore file times")
        command = ["unzip", "-q", "PCW-MC-01.zip", "-d", "unpacked"]
    else:
        pytest.skip("unzip is not installed")

    bundle.main()
    destination = builds.parent / "release-bundle/pcb"
    subprocess.run(command, cwd=destination, check=True, timeout=PROCESS_TIMEOUT)
    with ZipFile(destination / "PCW-MC-01.zip") as archive:
        for name in archive.namelist():
            path = destination / "unpacked" / name
            assert localtime(path.stat().st_mtime)[:6] == ZIP_TIME
            assert path.read_bytes() == archive.read(name)


@pytest.mark.parametrize(
    ("key", "missing"),
    [
        *(("review_sha256", name) for name in bundle.DESIGN_FILES),
        *(("files_sha256", f"PHYSICLAW-PCW-MC-R5-{s}") for s in bundle.JLC_SUFFIXES),
    ],
)
def test_missing_manifest_entry_rejects_stale_file(builds, key, missing):
    path = builds / "PCW-MC-R5/output/review/manifest.json"
    manifest = json.loads(path.read_bytes())
    del manifest[key][missing]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing from build manifest"):
        bundle.main()
    assert not list((builds.parent / "release-bundle/pcb").glob("*.zip"))


@pytest.mark.parametrize(
    "path",
    [
        "kicad/PCW-MC-01.kicad_pcb",
        "output/jlc/PHYSICLAW-PCW-MC-01-BOM.csv",
        "output/review/schematic.html",
    ],
)
def test_changed_files(builds, path):
    board = builds / "PCW-MC-01"
    (board / path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed|Invalid build file"):
        bundle.board_files(board)


def test_wrong_board(builds):
    board = builds / "PCW-MC-01"
    manifest = "output/review/manifest.json"
    (board / manifest).write_bytes((builds / "PCW-MC-R5" / manifest).read_bytes())
    with pytest.raises(ValueError, match="Wrong build"):
        bundle.board_files(board)


@pytest.mark.parametrize(
    "names", [("top.jpg",), ("bottom.jpg",), ("top.jpg", "bottom.jpg", "side.jpg")]
)
def test_loose_photos_leave_both_archives_unchanged(builds, names):
    destination = builds.parent / "release-bundle/pcb"
    bundle.main()
    hashes = build.file_list(destination)
    for board in build.BOARDS:
        photos = builds / board / "photos"
        photos.mkdir()
        for name in names:
            (photos / name).write_bytes(b"loose photo")
    bundle.main()
    assert build.file_list(destination) == hashes
