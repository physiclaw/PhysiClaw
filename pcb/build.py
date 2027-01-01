# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow==13.0.0", "resvg-py==0.5.0", "sexpdata==1.0.2"]
# ///
"""Check PhysiClaw boards and build their JLCPCB order and review files."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from platform import python_version
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb.tools.board_data import (
    GERBERS,
    assembly,
    check_paste,
    geometry,
    jlc_prefix,
    require,
)
from pcb.tools.board_views import write_views
from pcb.tools.kicad_board import Board
from pcb.tools.kicad_cli import KiCad, digest

ROOT = Path(__file__).resolve().parent
BOARDS = {
    "PCW-MC-01": (70, {"U3": 12, "U9": 16, "U10": 16}),
    "PCW-MC-C3": (50, {"U3": 12, "U8": 16, "U9": 16}),
    "PCW-MC-R5": (50, {"U3": 9, "U8": 16, "U9": 16}),
    "PCW-MC-S3": (60, {"U3": 12, "U8": 16, "U9": 16}),
}
LAYERS = (
    "F.Cu,In1.Cu,In2.Cu,B.Cu,F.Mask,B.Mask,F.Paste,F.Silkscreen,B.Silkscreen,Edge.Cuts"
)
RENDER_FILES = ("view/3d-assembly.png", "view/3d-top.png", "view/3d-underside.png")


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
    run: KiCad, editor: str, check: str, report: Path, source: Path, *options: str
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


def verify_gerbers(cam: Path, width: int) -> None:
    files = list(cam.iterdir())
    layers = {p.suffix[1:]: p for p in files}
    require(
        len(files) == len(GERBERS) and layers.keys() == GERBERS.keys(),
        "Unexpected Gerber layer set",
    )
    for layer, function in GERBERS.items():
        plot = layers[layer].read_text(encoding="utf-8")
        records = (
            "%TF.SameCoordinates,Original*%",
            "%MOMM*%",
            "%FSLAX46Y46*%",
            f"%TF.FileFunction,{function}*%",
        )
        require(
            all(record in plot for record in records),
            "Incorrect Gerber layer or origin: " + layer,
        )
        if layer == "gm1":
            verify_outline(plot, width)


def verify_outline(outline: str, width: int) -> None:
    edges = []
    previous = None
    for x, y, mode in re.findall(r"^X(-?\d+)Y(-?\d+)D0([12])\*$", outline, re.M):
        point = (int(x) / 1e6, int(y) / 1e6)
        if mode == "1":
            require(previous is not None, "Outline starts without a move")
            edges.append(frozenset((previous, point)))
        previous = point
    corners = [(100, -50), (100 + width, -50), (100 + width, -100), (100, -100)]
    require(
        len(edges) == 4
        and set(edges)
        == {frozenset((corners[i - 1], corner)) for i, corner in enumerate(corners)},
        "Incorrect board outline or plot origin",
    )


def export_fabrication(
    pcb: Path, cam: Path, fabrication: Path, run: KiCad, *, width: int
) -> None:
    """Export and check the copper plots, drill files and electrical test netlist."""
    run.export(
        pcb,
        "gerbers",
        cam,
        "--subtract-soldermask",
        "--layers",
        LAYERS,
        "--precision",
        "6",
    )
    # The CAM order uses the stackup specified in the README.
    for job in cam.glob("*.gbrjob"):
        job.unlink()
    verify_gerbers(cam, width)
    run.export(
        pcb,
        "drill",
        cam,
        "--excellon-separate-th",
        "--excellon-units",
        "mm",
        "--excellon-oval-format",
        "alternate",
        "--drill-origin",
        "absolute",
        "--excellon-zeros-format",
        "decimal",
    )
    run.export(pcb, "ipcd356", fabrication / f"{jlc_prefix(pcb)}.d356")


def build_manifest(
    root: Path,
    work: Path,
    board: Board,
    version: str,
    counts: dict[str, int],
    source_cad: dict[str, str],
) -> dict[str, object]:
    sources = {f"kicad/{name}": sha for name, sha in source_cad.items()}
    tools = ROOT / "tools"
    for path in (
        ROOT / "build.py",
        root / "jlc-parts.csv",
        root / "README.md",
        *sorted(tools.glob("*.py")),
        *sorted((tools / "explorer").glob("*")),
    ):
        if path.is_file():
            sources[path.relative_to(root, walk_up=True).as_posix()] = digest(path)
    return {
        "board": root.name,
        "version": board.revision,
        "python": python_version(),
        "status": "first article pending factory and bench approval",
        "kicad": version,
        "counts": counts,
        "source_sha256": sources,
        "fabrication_sha256": file_list(work / "cam"),
        "files_sha256": file_list(work / "jlc"),
        "review_sha256": file_list(work / "review"),
    }


def cached_renders(
    root: Path, version: str, source_cad: dict[str, str]
) -> dict[str, bytes]:
    """Keep KiCad ray-tracing noise out of repeated builds of the same board."""
    review = root / "output/review"
    try:
        previous = json.loads((review / "manifest.json").read_bytes())
        if previous["board"] != root.name or previous["kicad"] != version:
            return {}
        sources = previous["source_sha256"]
        for name in (
            f"{root.name}.kicad_pcb",
            f"{root.name}.kicad_pro",
            f"{root.name}.kicad_dru",
            "libraries/sources.json",
        ):
            if sources[f"kicad/{name}"] != source_cad[name]:
                return {}
        for tool in ("board_views.py", "model_details.py", "kicad_cli.py"):
            if sources[f"../tools/{tool}"] != digest(root.parent / "tools" / tool):
                return {}
        images = {}
        for file in RENDER_FILES:
            data = (review / file).read_bytes()
            if sha256(data).hexdigest() != previous["review_sha256"][file]:
                return {}
            images[file] = data
        return images
    except (OSError, KeyError, TypeError, ValueError):
        # A missing or incomplete previous build is a normal cold start.
        return {}


def build(
    work: Path, *, project: str, check_only: bool, render_3d: bool, verbose: bool
) -> tuple[Path, ...]:
    root = ROOT / project
    width, thermal_counts = BOARDS[project]
    run = KiCad(work, verbose=verbose)
    output = run("version", capture=True)
    assert output is not None
    version = output.strip()
    major = re.match(r"(\d+)\.", version)
    require(major and int(major[1]) >= 10, "Use KiCad CLI 10 or newer for this board")
    print(f"{styled(project, '1')}  |  KiCad {version}\n", flush=True)

    stage(1, "Check the schematic and PCB")
    # Refill a private copy so every export uses the same checked copper.
    cad = shutil.copytree(
        root / "kicad",
        work / "kicad",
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
    source_cad = {} if check_only else file_list(cad)
    pcb = cad / f"{project}.kicad_pcb"
    sch = cad / f"{project}.kicad_sch"
    dist, review, cam = work / "jlc", work / "review", work / "cam"
    checks = review / "checks"
    checks.mkdir(parents=True)
    check_design(run, "sch", "erc", checks / "erc.json", sch)
    print(
        f"      {styled('PASS', '32')}  Schematic electrical rules (ERC)",
        flush=True,
    )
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

    board = Board(pcb)
    if check_only:
        return ()

    prefix = jlc_prefix(pcb)
    fabrication = dist / "fabrication"
    fill_and_cap = fabrication / f"{prefix}-fill-and-cap.csv"
    assy = review / "assembly"
    for directory in (cam, assy, fabrication):
        directory.mkdir(parents=True)
    stage(2, "Export fabrication and assembly files")
    netlist = work / "net.xml"
    positions = work / "native-pos.csv"
    run.export(sch, "netlist", netlist, "--format", "kicadxml")
    export_fabrication(pcb, cam, fabrication, run, width=width)
    run.export(
        pcb,
        "pos",
        positions,
        "--exclude-dnp",
        "--side",
        "front",
        "--units",
        "mm",
        "--format",
        "csv",
    )
    counts = assembly(
        board,
        netlist,
        positions,
        root / "jlc-parts.csv",
        assy,
        bom_path=dist / f"{prefix}-BOM.csv",
        cpl_path=dist / f"{prefix}-CPL-mm.csv",
    )
    drill_counts, capped = geometry(
        board, cam, fill_and_cap, assy, thermal_counts=thermal_counts
    )
    counts.update(drill_counts)
    counts.update(check_paste(board, next(cam.glob("*.gtp"))))
    print(
        f"      {counts['SMT']} surface-mount parts, {counts['THT']} through-hole parts, "
        f"{counts['filled_and_capped']} filled and capped vias",
        flush=True,
    )

    stage(3, "Generate design review files")
    run.export(sch, "pdf", review / "schematic.pdf", "--theme", "_builtin_default")
    write_views(
        board,
        root,
        work,
        run,
        capped,
        render_3d=render_3d,
        cached_images=cached_renders(root, version, source_cad) if render_3d else None,
    )
    if render_3d:
        for name in RENDER_FILES:
            require((review / name).stat().st_size, f"Empty 3D image: {name}")

    stage(4, "Verify the Gerber archive and record build details")
    gerbers = dist / f"{prefix}-Gerbers.zip"
    archive(cam, gerbers)
    with ZipFile(gerbers) as check:
        require(check.testzip() is None, "Gerber archive integrity check failed")
    manifest = build_manifest(root, work, board, version, counts, source_cad)
    (review / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return dist, review


@contextmanager
def publish(work: Path, outputs: Iterable[Path]) -> Iterator[None]:
    """Keep the lock and recovery copies until all selected boards are published."""
    # Replace files in place so open output directories need not be renamed.
    output_root = work.parent
    lock = output_root / ".publish-lock"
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
            destination = output_root / output.name
            incoming.update(
                (destination / path.relative_to(output), path)
                for path in output.rglob("*")
                if path.is_file()
            )
            existing.update(path for path in destination.rglob("*") if path.is_file())

        # The manifest describes both trees; publish it only after their contents.
        manifest = output_root / "review/manifest.json"
        for destination in sorted(
            incoming.keys() | existing, key=lambda path: (path == manifest, path)
        ):
            if destination in existing:
                backup = previous / destination.relative_to(output_root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(destination, backup)
            if destination in incoming:
                destination.parent.mkdir(parents=True, exist_ok=True)
                incoming[destination].replace(destination)
            else:
                destination.unlink()  # Remove stale outputs, including old 3D renders.
            changed.append(destination)
        yield
    except BaseException as error:
        for destination in reversed(changed):
            assert previous is not None
            backup = previous / destination.relative_to(output_root)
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
    parser.add_argument(
        "--board", choices=BOARDS, help="build only this board (default: all)"
    )
    parser.add_argument(
        "--check", action="store_true", help="check without exporting fabrication files"
    )
    parser.add_argument("--verbose", action="store_true", help="show all KiCad output")
    parser.add_argument(
        "--3d",
        dest="render_3d",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="render the populated board by default, downloading missing models as needed",
    )
    args = parser.parse_args()
    projects = (args.board,) if args.board else tuple(BOARDS)
    start = perf_counter()
    project = "PCB"
    try:
        with ExitStack() as stack:
            pending = {}
            for project in projects:
                output = ROOT / project / "output"
                output.mkdir(exist_ok=True)
                temp = tempfile.TemporaryDirectory(prefix=".build-", dir=output)
                work = Path(stack.enter_context(temp))
                outputs = build(
                    work,
                    project=project,
                    check_only=args.check,
                    render_3d=args.render_3d,
                    verbose=args.verbose,
                )
                pending[project] = work, outputs

            if args.check:
                return
            stage(5, "Publish the build outputs")
            for project in projects:
                stack.enter_context(publish(*pending[project]))
    except subprocess.CalledProcessError as error:
        operation = " ".join(arg for arg in error.cmd[1:4] if not arg.startswith("-"))
        raise SystemExit(
            f"{project} build failed. {Path(error.cmd[0]).stem} {operation} exited with status {error.returncode}."
        ) from None
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(f"{project} build failed. {error}") from None
    print(f"\n{styled('BUILD COMPLETE', '1;32')}  {perf_counter() - start:.1f} s")
    for project in projects:
        print(f"Files in {ROOT / project / 'output'}")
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
        (
            "review/view/routing-reference.png",
            "Colour routing map with component references",
        ),
        ("review/checks/", "KiCad check reports"),
        ("review/manifest.json", "Build details and file checksums"),
    ):
        print(f"  {path:<21} {description}")
    if args.render_3d:
        print(f"  {'review/view/':<21} 3D assembly, top and underside images")


if __name__ == "__main__":
    main()
