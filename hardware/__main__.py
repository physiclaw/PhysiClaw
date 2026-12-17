"""Build and check PhysiClaw hardware from the repository root.

CAD commands (prefix these with uv run --locked --group cad)

    python -m hardware parts [--custom] [--standard]   Export part STEP files
    python -m hardware build [--bom] [--bom-delta]     Build assembly STEP models and SVG illustrations
    python -m hardware blender [--video] [NN ...]      Generate assembly scenes, stills and videos
    python -m hardware step <stem>                     Build one assembly step and its cumulative parts list
    python -m hardware print                           Package custom parts for printing

Documents and source checks (prefix these with uv run --locked)

    python -m hardware check                           Check hardware source consistency
    python -m hardware manual [--pdf]                  Build the assembly manual
    python -m hardware sourcing [--scaffold]           Build the sourcing guide
    python -m hardware url                             Select and record supplier links for review
    python -m hardware drawing [--pdf]                 Build frame cut-and-drill drawings

Hardware releases

    uv run --locked --group cad python -m hardware release prepare --version X.Y
    uv run --locked python -m hardware release verify --version X.Y
    uv run --locked python -m hardware release publish --version X.Y

Each subcommand accepts --help. PDF output requires a supported browser.
"""

import argparse
import subprocess
import sys
from typing import TYPE_CHECKING

from hardware import buildlog
from hardware.build_lock import locked_main
from hardware.port.processes import (
    CancellationEvent,
    cancel_on_interrupt,
    is_interrupted,
    owned_process,
)

if TYPE_CHECKING:
    from hardware.parts.base import BasePart, ModelShape


# Arguments passed to the Python interpreter for each delegated command.
_DELEGATED: dict[str, list[str]] = {
    "build": ["-m", "hardware.cached_build"],
    "blender": ["-m", "hardware.blender"],
    "check": ["-m", "hardware.check"],
    "print": ["-m", "hardware.parts.build_custom_parts"],
    "manual": ["-m", "hardware.documents.manual.build"],
    "sourcing": ["-m", "hardware.documents.sourcing.build"],
    "url": ["-m", "hardware.documents.sourcing.urls"],
    "drawing": ["-m", "hardware.documents.drawing.extrusion"],
    "release": ["-m", "hardware.release"],
}


def _parts(argv: list[str]) -> int:
    """Export the selected parts. Import CAD modules only when this command runs."""
    parser = argparse.ArgumentParser(prog="python -m hardware parts")
    parser.add_argument(
        "--custom", action="store_true", help="export custom parts (default)"
    )
    parser.add_argument("--standard", action="store_true", help="export standard parts")
    buildlog.add_arguments(parser)
    args = parser.parse_args(argv)

    from hardware.parts.export import export_all
    from hardware.scheme import STEP_DIR

    parts: list[BasePart[ModelShape]] = []
    if args.standard:
        from hardware.parts.export_standard import ALL_PARTS as standard_parts

        parts.extend(standard_parts)
    if args.custom or not args.standard:
        from hardware.parts.export_custom import ALL_PARTS as custom_parts

        parts.extend(custom_parts)
    with buildlog.command(
        "Hardware part exports", args, name="parts", output_dir=STEP_DIR
    ) as run:
        STEP_DIR.mkdir(parents=True, exist_ok=True)
        export_all(parts)
        run.summary = f"{len(parts)} parts"
    return 0


def _delegate(
    prefix: list[str], argv: list[str], *, cooperative_cancel: bool = False
) -> int:
    """Run the module in a child process and forward its arguments.

    Return 130 on interruption. The CAD dispatcher can stop its workers
    cooperatively before the parent exits.
    """
    if prefix[:1] == ["-m"]:
        prefix = ["-m", "hardware._run", *prefix[1:]]
    cancelled = CancellationEvent()
    with (
        cancel_on_interrupt(cancelled),
        owned_process([sys.executable, *prefix, *argv]) as owner,
    ):
        child = owner.process
        # Record signals without raising inside Popen.wait: an interrupt during
        # lock acquisition can otherwise leave its waitpid lock held forever.
        while not cancelled.is_set():
            try:
                returncode = child.wait(timeout=0.1)
                if cancelled.is_set():
                    break
                if is_interrupted(returncode):
                    return 130
                return 128 - returncode if returncode < 0 else returncode
            except subprocess.TimeoutExpired:
                pass
        # Allow the child to finish its worker cleanup and saved summary.
        owner.stop(timeout=10, cooperative_cancel=cooperative_cancel)
        return 130


@locked_main
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0

    cmd, *rest = argv
    if cmd == "parts":
        return _parts(rest)
    if cmd == "step":
        if not rest:
            print("usage: python -m hardware step <procedure_stem>", file=sys.stderr)
            return 2
        if rest[0] in ("-h", "--help"):
            return _delegate(_DELEGATED["build"], rest)
        stem, *step_args = rest
        # Use the regular build pipeline for one procedure and request its BOM.
        return _delegate(
            ["-m", "hardware.assembly.build_procedures", "--bom", "--stems", stem],
            step_args,
            cooperative_cancel=True,
        )
    if cmd in _DELEGATED:
        # The CAD dispatcher polls CancellationEvent. Other stages need an
        # actual interrupt even though they inherit its cancellation marker.
        return _delegate(_DELEGATED[cmd], rest, cooperative_cancel=cmd == "build")

    print(f"python -m hardware: unknown command {cmd!r}\n", file=sys.stderr)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
