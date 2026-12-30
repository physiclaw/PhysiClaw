"""Package checked PCB builds without rerunning KiCad."""

import json
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import localtime
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

from pcb.build import BOARDS, ROOT
from pcb.tools.board_data import jlc_prefix, require
from pcb.tools.kicad_cli import digest

DESIGN_FILES = (
    "schematic.html",
    "schematic.pdf",
    "pcb-routing.en.html",
    "pcb-routing.zh.html",
)
JLC_SUFFIXES = ("Gerbers.zip", "BOM.csv", "CPL-mm.csv", "panel.jpg")


def verify_sources(root: Path, sources: Mapping[str, str]) -> None:
    require(f"kicad/{root.name}.kicad_pcb" in sources, "Missing PCB source checksum")
    for name, expected in sources.items():
        # Both boards use build tools in the parent pcb/ directory.
        path = (root / name).resolve()
        require(path.is_relative_to(root.parent), f"Invalid source path: {name}")
        require(digest(path) == expected, f"Source changed: {path}")


def checked_file(path: Path, checksums: Mapping[str, str]) -> bytes:
    require(path.resolve() == path, f"Invalid bundle path: {path}")
    require(path.name in checksums, f"Missing from build manifest: {path.name}")
    data = path.read_bytes()
    require(
        data and sha256(data).hexdigest() == checksums[path.name],
        f"Invalid build file: {path}",
    )
    return data


def board_files(root: Path) -> dict[str, bytes]:
    output = root / "output"
    review = output / "review"
    manifest = json.loads((review / "manifest.json").read_bytes())
    require(manifest["board"] == root.name, f"Wrong build for {root.name}")
    verify_sources(root, manifest["source_sha256"])

    files = {}
    prefix = jlc_prefix(root)
    for suffix in JLC_SUFFIXES:
        name = f"jlc/{prefix}-{suffix}"
        files[name] = checked_file(output / name, manifest["files_sha256"])
    for name in DESIGN_FILES:
        files[f"design/{name}"] = checked_file(review / name, manifest["review_sha256"])

    with ZipFile(BytesIO(files[f"jlc/{prefix}-Gerbers.zip"])) as gerbers:
        hashes = {
            name: sha256(gerbers.read(name)).hexdigest() for name in gerbers.namelist()
        }
        require(
            hashes == manifest["fabrication_sha256"], f"Wrong Gerbers for {root.name}"
        )

    return files


def main() -> None:
    packed_at = localtime()[:6]
    destination = ROOT.parent / "release-bundle/pcb"
    destination.mkdir(parents=True, exist_ok=True)
    # Check both builds before replacing either archive.
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        for board in BOARDS:
            files = board_files(ROOT / board)
            with ZipFile(staging / f"{board}.zip", "w") as archive:
                for name, data in sorted(files.items()):
                    info = ZipInfo(name, date_time=packed_at)
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, data, compress_type=ZIP_DEFLATED)
        for board in BOARDS:
            target = destination / f"{board}.zip"
            (staging / target.name).replace(target)
            print(target)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        raise SystemExit(f"PCB packaging failed. {error}") from None
