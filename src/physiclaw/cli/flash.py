"""Flash a PhysiClaw FluidNC bundle to an MKS DLC32 or PCW-MC-01.

The command writes the bundle's images at the board's fixed flash offsets using
esptool in a temporary uv environment. It is intended for boards without secure
boot or flash encryption.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import stat
import subprocess
import tempfile
import zipfile
import zlib
from collections import deque
from collections.abc import Callable
from contextlib import closing, suppress
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated
from urllib.error import HTTPError

import typer

from physiclaw.cli._flash_layout import FLASH_OFFSETS, FLASH_SIZE, validate_images
from physiclaw.cli._flash_output import FlashOutput
from physiclaw.cli._format import exit_error, info, next_hint, ok, section
from physiclaw.cli._http import http_get, stream
from physiclaw.common.terminal import plain_text

if TYPE_CHECKING:
    from serial.tools.list_ports_common import ListPortInfo

MKS = "mks-dlc32"
PCW = "pcw-mc-01"
BOARD_NAMES = {MKS: "MKS-DLC32 V2.1", PCW: "PCW-MC-01 v1.0"}
USB_BOARDS = {(0x1A86, 0x7523): MKS, (0x10C4, 0xEA60): PCW}

# Version-stable URL — the served bundle is whichever release the site last
# published (see firmware/README.md for the build + publish flow).
FIRMWARE_URL = "https://physiclaw.ai/downloads/firmware/fluidnc.zip"
CHIP = "esp32"
BAUD = 115200  # matches the firmware guide's install speed

FLASH_LAYOUT = [(hex(offset), name) for name, offset in FLASH_OFFSETS.items()]
# esptool address, bundle-relative name, verified contents
type _Image = tuple[str, str, bytes]

# Run esptool without making it a permanent dependency. Catch its errors in
# the child so a FatalError (e.g. "No serial data received") exits cleanly with
# a one-line reason instead of dumping a Python traceback to the terminal —
# the parent then prints the friendly checklist. SystemExit (esptool's own
# clean exits) is a BaseException, so it passes straight through.
_ESPTOOL_RUN = (
    "import esptool, sys\n"
    "try:\n"
    "    esptool.main(sys.argv[1:])\n"
    "except Exception as e:\n"
    "    print(f'esptool: {e}', file=sys.stderr)\n"
    "    sys.exit(1)\n"
)


def _bundle_root(zf: zipfile.ZipFile) -> str:
    """The single checksum manifest anchors all paths, even in a wrapper folder."""
    names = zf.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Duplicate file in the firmware bundle.")
    manifests = [name for name in names if PurePosixPath(name).name == "checksums.json"]
    if not manifests:
        raise ValueError(
            "Missing checksums.json. Run `make firmware` from the repository root "
            "and retry with --bundle firmware/output/fluidnc.zip."
        )
    if len(manifests) > 1:
        raise ValueError("Multiple firmware bundles in the archive.")
    return manifests[0].removesuffix("checksums.json")


def _read_member(zf: zipfile.ZipFile, name: str) -> bytes:
    try:
        member = zf.getinfo(name)
    except KeyError:
        raise ValueError(f"{name} missing from the firmware bundle.") from None
    mode = stat.S_IFMT(member.external_attr >> 16)
    if member.is_dir() or (member.create_system == 3 and mode not in (0, stat.S_IFREG)):
        raise ValueError(f"{name} must be a regular file.")
    if not member.file_size:
        raise ValueError(f"{name} is empty.")
    if member.file_size > FLASH_SIZE:
        raise ValueError(f"{name} exceeds the 4 MiB flash size.")
    return zf.read(member)


def _download() -> io.BytesIO:
    buf = io.BytesIO()
    try:
        with http_get(FIRMWARE_URL) as r:
            stream(r, buf.write, "  firmware")
    except (OSError, HTTPException) as e:
        if isinstance(e, HTTPError):
            with suppress(OSError):
                e.close()
        exit_error(f"Download failed: {e}\n  {FIRMWARE_URL}")

    return buf


def _read_bundle(zf: zipfile.ZipFile, board: str | None) -> tuple[list[_Image], str]:
    root = _bundle_root(zf)
    checksums = json.loads(_read_member(zf, root + "checksums.json"))
    if not isinstance(checksums, dict):
        raise ValueError("Invalid checksums.json.")

    def verified(name: str) -> bytes:
        data = _read_member(zf, root + name)
        if checksums.get(name) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"{name} failed its SHA-256 check.")
        return data

    version = verified("fluidnc_version.txt").decode().strip()
    if not version:
        raise ValueError("Missing FluidNC version.")

    layout = FLASH_OFFSETS.copy()
    filesystem_offset = layout.pop("littlefs.bin")
    targets = BOARD_NAMES if board is None else (board,)
    for target in targets:
        config = f"{target}/config.yaml"
        labels = [
            line
            for line in verified(config).decode().splitlines()
            if line.partition(":")[0].rstrip().lower() == "board"
        ]
        if labels != [f"board: {BOARD_NAMES[target]}"]:
            raise ValueError(f"{config} does not match {BOARD_NAMES[target]}.")
        layout[f"{target}/littlefs.bin"] = filesystem_offset

    images = {name: verified(name) for name in layout}
    validate_images(images)
    plan = [(hex(offset), name, images[name]) for name, offset in layout.items()]
    return plan, version


def _prepare_bundle(board: str | None, bundle: Path | None) -> tuple[list[_Image], str]:
    """Validate the selected board and images before any erase or write."""
    source = bundle if bundle is not None else _download()
    try:
        with zipfile.ZipFile(source) as zf:
            return _read_bundle(zf, board)
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, zlib.error) as e:
        exit_error(f"Could not prepare firmware bundle: {e}")


def _detect_port() -> ListPortInfo:
    """Select one USB-serial port without probing (a blank board won't reply)."""
    from physiclaw.core.hardware.grbl import candidate_port_infos

    ports = candidate_port_infos()
    if not ports:
        exit_error(
            "No USB serial port detected.\n"
            "  Check the 12 V power supply, USB data cable, and CH340 or CP210x driver."
        )
    if len(ports) > 1:
        choices = "\n".join(f"    --port {p.device}" for p in ports)
        exit_error(
            "Multiple USB serial ports detected.\n"
            "  Add the control board's port to your command.\n\n"
            f"{choices}"
        )
    return ports[0]


def _port_key(port: str) -> str:
    # COM12 and \\.\COM12 name the same serial device, not filesystem paths.
    if match := re.fullmatch(r"(?:\\\\[.?]\\)?(COM[0-9]+)", port, re.IGNORECASE):
        return match[1].upper()
    # pyserial lists macOS callout ports, while esptool also accepts tty names.
    path = os.path.normcase(os.path.realpath(port))
    if path.startswith("/dev/tty."):
        return "/dev/cu." + path.removeprefix("/dev/tty.")
    return path


def _select_target(port: str | None, board: str | None) -> tuple[str, str]:
    """Use USB metadata only. A serial probe could reset a running controller."""
    from physiclaw.core.hardware.grbl import NATIVE_SERIAL

    if port is not None:
        # Also check explicit ports, including Linux by-id symlinks.
        device = _port_key(port)
        entry = next(
            (p for p in NATIVE_SERIAL.list_ports() if _port_key(p.device) == device),
            None,
        )
        if device.startswith("COM"):
            port = device
    else:
        entry = _detect_port()
        port = entry.device
    detected = USB_BOARDS.get((entry.vid, entry.pid)) if entry else None
    if board and detected and board != detected:
        exit_error(
            f"{port} has the USB bridge used by {BOARD_NAMES[detected]}, "
            f"which conflicts with --board {board}. Check the port and board."
        )
    target = board or detected
    if target is None:
        exit_error(
            f"Unrecognized USB bridge on {port}. Check the board and specify "
            f"--board {MKS} or --board {PCW}."
        )
    return port, target


def _run_esptool(cmd: list[str], on_line: Callable[[str], None]) -> None:
    """Drain both child streams together; UTF-8 and pipes work on every host."""
    tail: deque[str] = deque(maxlen=12)
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
    ) as process:
        assert process.stdout is not None
        try:
            for raw in process.stdout:
                line = plain_text(raw).strip()
                if line:
                    tail.append(line)
                    on_line(line)
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, cmd, output="\n".join(tail))


def _uv_esptool(args: list[str], *, verbose: bool = False) -> None:
    cmd = [
        "uv",
        "run",
        "--no-project",
        "--with",
        "esptool>=4,<5",
        "python",
        "-c",
        _ESPTOOL_RUN,
        *args,
    ]
    if not verbose:
        typer.echo(info("Preparing flasher and connecting to board …"))
    try:
        with closing(FlashOutput(verbose=verbose)) as output:
            _run_esptool(cmd, output.feed)
    except FileNotFoundError:
        exit_error("`uv` not found on PATH — esptool runs inside uv.")
    except subprocess.CalledProcessError as e:
        detail = (
            "\n".join(f"  {line}" for line in e.output.splitlines()) + "\n"
            if e.output and not verbose
            else ""
        )
        exit_error(
            "Flashing failed.\n"
            + detail
            + "  Check the USB connection and close any app using the serial port.\n"
            "  Switch on the 12 V power adaptor.\n"
            "  Add --verbose to your command for full output.",
            code=e.returncode or 1,
        )


def _flash_images(
    port: str, images: list[_Image], *, erase: bool, verbose: bool
) -> None:
    """Stage every image before opening a single esptool connection."""
    write = [
        "--chip", CHIP, "--port", port, "--baud", str(BAUD),
        "--before", "default_reset", "--after", "hard_reset",
        "write_flash", "-z",
        "--flash_mode", "dio", "--flash_freq", "80m", "--flash_size", "detect",
    ]  # fmt: skip
    if erase:
        write.append("--erase-all")

    with tempfile.TemporaryDirectory(prefix="physiclaw-fw-") as td:
        try:
            for offset, name, data in images:
                path = Path(td) / Path(name).name
                path.write_bytes(data)
                write.extend((offset, str(path)))
        except OSError as error:
            exit_error(f"Could not prepare firmware bundle: {error}")

        typer.echo()
        action = "Erasing chip and flashing firmware" if erase else "Flashing firmware"
        typer.echo(section(f"[3/3] {action} …"))
        typer.echo(info("About a minute. Keep the board connected."))
        typer.echo()
        _uv_esptool(write, verbose=verbose)


def flash(
    port: Annotated[
        str | None,
        typer.Option("--port", help="Serial port (default: auto-detect)."),
    ] = None,
    board: Annotated[
        str | None,
        typer.Option(
            "--board",
            help=(
                "mks-dlc32 (mks) or pcw-mc-01 (pcw). "
                "By default, flashing detects the board over USB and a dry run previews both."
            ),
        ),
    ] = None,
    bundle: Annotated[
        Path | None,
        typer.Option(
            "--bundle",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Use a local fluidnc.zip instead of downloading.",
        ),
    ] = None,
    erase: Annotated[
        bool,
        typer.Option(
            "--erase",
            help="Erase the whole chip, including saved settings, before writing.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview firmware without accessing a board."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show the full uv and esptool output."),
    ] = False,
) -> None:
    """Install FluidNC and replace the MKS DLC32 or PCW-MC-01 filesystem."""
    if port is not None and not port.strip():
        raise typer.BadParameter(
            "The serial port cannot be blank.", param_hint="--port"
        )
    if board is not None:
        board = board.lower()
        board = {"mks": MKS, "pcw": PCW}.get(board, board)
        if board not in BOARD_NAMES:
            raise typer.BadParameter(f"Choose {MKS} or {PCW}.", param_hint="--board")
    typer.echo(section("PhysiClaw · Firmware flash"))
    if dry_run:
        typer.echo(info("Dry run — preview only, no board required."))
        dev = None
        if port:
            typer.echo(info(f"Preview port: {port} (not checked)"))
            typer.echo()
    else:
        typer.echo(section("[1/3] Finding control board …"))
        try:
            dev, board = _select_target(port, board)
        except OSError as error:
            exit_error(f"Could not list serial ports: {error}")
        if port:
            typer.echo(info(f"Using port: {dev} (--port)"))
        else:
            typer.echo(ok(f"USB serial port found: {dev}"))
        typer.echo()

    if board is not None:
        typer.echo(info(f"{BOARD_NAMES[board]} · FluidNC firmware"))
    action = f"Reading firmware from {bundle}" if bundle else "Downloading firmware"
    stage = "[1/2]" if dry_run else "[2/3]"
    typer.echo(section(f"{stage} {action} …"))
    images, version = _prepare_bundle(board, bundle)
    typer.echo(ok(f"Firmware: FluidNC {version}"))

    if dev is None:
        typer.echo()
        typer.echo(section("[2/2] Preview"))
        if board is None:
            typer.echo(info("USB detection selects one filesystem when flashing."))
        typer.echo(info(f"{'Image':<24} {'Address':>10}"))
        for offset, name, _ in images:
            typer.echo(info(f"{name:<24} {offset:>10}"))
        if erase:
            typer.echo()
            typer.echo(info("--erase: would erase the chip before writing."))
        typer.echo()
        typer.echo(ok("Preview complete. The board was not changed."))
        return

    _flash_images(dev, images, erase=erase, verbose=verbose)
    typer.echo()
    typer.echo(ok("Done — firmware and machine configuration installed."))
    typer.echo()
    command = "physiclaw testdrive"
    if port:
        command += f" --port {shlex.quote(dev)}"
    typer.echo(next_hint(command, description="test movement and tapping."))
