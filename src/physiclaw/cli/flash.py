"""Flash Paw to an MKS DLC32 or PCW-MC-01.

The command writes the bundle's images at the board's fixed flash offsets using
esptool in a temporary uv environment. It is intended for boards without secure
boot or flash encryption.
"""

from __future__ import annotations

import hashlib
import io
import os
import shlex
import stat
import subprocess
import tempfile
import zipfile
import zlib
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack, closing, suppress
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated
from urllib.error import HTTPError

import typer

from physiclaw.cli._flash_output import FlashOutput
from physiclaw.cli._format import exit_error, info, next_hint, ok, section
from physiclaw.cli._http import http_get, stream
from physiclaw.common import paths
from physiclaw.common.firmware import (
    BOARD_NAMES,
    FLASH_OFFSETS,
    FLASH_SIZE,
    MKS,
    PCW,
    validate_filesystem,
    validate_images,
    validate_profile,
)
from physiclaw.common.terminal import plain_text
from physiclaw.common.text import strict_json
from physiclaw.port.locks import FileLockBusy, exclusive_file_lock

if TYPE_CHECKING:
    from serial.tools.list_ports_common import ListPortInfo

    from physiclaw.core.hardware.grbl import USBPort

FIRMWARE_URL = "https://physiclaw.ai/downloads/firmware/paw.zip"
_LOCAL_BUILD_HINT = (
    "Run `make firmware` from the repository root "
    "and retry with --bundle firmware/esp32/target/paw.zip."
)
CHIP = "esp32"
BAUD = 115200  # matches the firmware guide's install speed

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
        raise ValueError(f"Missing checksums.json. {_LOCAL_BUILD_HINT}")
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
        exit_error(f"Download failed: {e}\n  {FIRMWARE_URL}\n  {_LOCAL_BUILD_HINT}")

    return buf


def _read_bundle(zf: zipfile.ZipFile, board: str | None) -> tuple[list[_Image], str]:
    root = _bundle_root(zf)
    checksums = strict_json(_read_member(zf, root + "checksums.json"))
    if not isinstance(checksums, dict):
        raise ValueError("Invalid checksums.json.")

    def verified(name: str) -> bytes:
        data = _read_member(zf, root + name)
        if checksums.get(name) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"{name} failed its SHA-256 check.")
        return data

    layout = FLASH_OFFSETS.copy()
    filesystem_offset = layout.pop("littlefs.bin")
    targets = BOARD_NAMES if board is None else (board,)
    for target in targets:
        layout[f"{target}/littlefs.bin"] = filesystem_offset

    images = {name: verified(name) for name in layout}
    version = validate_images(images)
    for target in targets:
        config = verified(f"{target}/config.yaml")
        validate_profile(config, target)
        validate_filesystem(images[f"{target}/littlefs.bin"], config, target)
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


def _flash_port(port: str | None) -> USBPort:
    """Use USB metadata only. A serial probe could reset a running controller."""
    from physiclaw.core.hardware.grbl import usb_port_info

    try:
        return usb_port_info(port if port is not None else _detect_port())
    except OSError as error:
        exit_error(f"Could not list serial ports: {error}")


def _select_target(port: str | None, board: str | None) -> tuple[USBPort, str]:
    selected = _flash_port(port)
    detected = selected.board
    if board and detected and board != detected:
        exit_error(
            f"{selected.device} has the USB bridge used by {BOARD_NAMES[detected]}, "
            f"which conflicts with --board {board}. Check the port and board."
        )
    target = board or detected
    if target is None:
        exit_error(
            f"Unrecognized USB bridge on {selected.device}. Check the board and specify "
            f"--board {MKS} or --board {PCW}."
        )
    return selected, target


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
            help="Use a local firmware ZIP instead of downloading.",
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
    """Install Paw and replace the MKS DLC32 or PCW-MC-01 filesystem."""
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
        selected = None
        if port:
            typer.echo(info(f"Preview port: {port} (not checked)"))
            typer.echo()
    else:
        typer.echo(section("[1/3] Finding control board …"))
        selected, board = _select_target(port, board)
        if port:
            typer.echo(info(f"Using port: {selected.device} (--port)"))
        else:
            typer.echo(ok(f"USB serial port found: {selected.device}"))
        typer.echo()

    if board is not None:
        typer.echo(info(f"Board: {BOARD_NAMES[board]}"))
    action = f"Reading firmware from {bundle}" if bundle else "Downloading firmware"
    stage = "[1/2]" if dry_run else "[2/3]"
    typer.echo(section(f"{stage} {action} …"))
    images, version = _prepare_bundle(board, bundle)
    typer.echo(ok(f"Firmware: {version}"))

    if selected is None:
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

    # esptool resets the board. Exclude the server and testdrive until it exits.
    with ExitStack() as resources:
        try:
            resources.enter_context(exclusive_file_lock(paths.runtime_lock_file()))
        except FileLockBusy:
            exit_error("Another PhysiClaw session is active. Stop it before flashing.")
        except OSError as error:
            exit_error(f"Cannot acquire the PhysiClaw runtime lock: {error}")
        # A hub can reassign a port while the firmware downloads.
        if _flash_port(selected.device) != selected:
            exit_error(
                f"USB device changed on {selected.device}. Check the board and retry."
            )
        _flash_images(selected.device, images, erase=erase, verbose=verbose)
    typer.echo()
    typer.echo(ok("Done — firmware and machine configuration installed."))
    typer.echo()
    command = "physiclaw testdrive"
    if port:
        command += f" --port {shlex.quote(selected.device)}"
    typer.echo(next_hint(command, description="test movement and tapping."))
