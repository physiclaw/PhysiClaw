"""Tests for `physiclaw.cli.flash` — FluidNC firmware flashing command.

The firmware download is mocked with an in-memory zip and esptool runs are
intercepted at the streaming runner, so no network or serial hardware is touched.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import logging
import stat
import subprocess
import sys
import zipfile
from collections.abc import Iterable
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
import serial as grbl_serial
import typer
from hypothesis import given, settings
from hypothesis import strategies as st
from serial.tools import list_ports
from typer.testing import CliRunner

from physiclaw import port as platform
from tests.flash_helpers import (
    LITTLEFS_SIZE,
    checksummed_table,
    flash_table,
    upstream_table,
)
from tests.symlink_helpers import symlink_to
from tests.terminal_fakes import Console

flash_mod = importlib.import_module("physiclaw.cli.flash")

app = typer.Typer()
app.command()(flash_mod.flash)
runner = CliRunner()
_IMAGE_NAMES = [name for _, name in flash_mod.FLASH_LAYOUT]


def _image_paths(cmd):
    """Check the esptool address/file pairs and return the staging paths."""
    pairs = cmd[-2 * len(_IMAGE_NAMES) :]
    paths = [Path(p) for p in pairs[1::2]]
    assert pairs[::2] == [offset for offset, _ in flash_mod.FLASH_LAYOUT]
    assert [p.name for p in paths] == _IMAGE_NAMES
    return paths


@pytest.fixture
def esptool(mocker):
    return mocker.patch.object(flash_mod, "_run_esptool")


def _usb_port(port, vid=0x1A86, pid=0x7523):
    return SimpleNamespace(device=port, description="USB serial", vid=vid, pid=pid)


@pytest.fixture(autouse=True)
def usb_ports(mocker):
    """Exercise USB metadata matching without listing the host's devices."""
    return mocker.patch.object(
        list_ports,
        "comports",
        return_value=[
            _usb_port(p) for p in ("fake-port", "COM12", "/dev/cu.usbserial-X")
        ],
    )


def _esptool_transcript():
    yield "Installed 13 packages in 25ms"
    yield "esptool.py v4.12.0"
    yield "Serial port COM12"
    yield "Connecting.........."
    yield "Chip is ESP32-D0WD (revision v1.1)"
    yield "MAC: f4:2d:c9:b9:68:d4"
    yield "Uploading stub..."
    yield "Auto-detected Flash size: 8MB"
    for offset, _ in flash_mod.FLASH_LAYOUT:
        yield f"Flash will be erased from {offset}..."
    for offset, name in flash_mod.FLASH_LAYOUT:
        yield "Compressed 1104320 bytes to 629167..."
        for percent in (2, 12, 26, 51, 75, 100):
            yield f"Writing at {offset}... ({percent} %)"
        seconds = "60.9" if name == "firmware.bin" else "0.1"
        yield f"Wrote 1104320 bytes (629167 compressed) at {offset} in {seconds} seconds..."
        yield "Hash of data verified."
    yield "Leaving..."
    yield "Hard resetting via RTS pin..."


def _replay_esptool(cmd, on_line):
    for line in _esptool_transcript():
        on_line(line)


_BUNDLE_CONTENTS = {
    "bootloader.bin": b"bootloader.bin",
    "partitions.bin": flash_table(),
    "boot_app0.bin": b"boot_app0.bin",
    "firmware.bin": b"firmware.bin",
    "fluidnc_version.txt": b"v9.9.9\n",
    "mks-dlc32/config.yaml": b"board: MKS-DLC32 V2.1\n",
    "mks-dlc32/littlefs.bin": b"MKS image".ljust(LITTLEFS_SIZE, b"\xff"),
    "pcw-mc-01/config.yaml": b"board: PCW-MC-01 v1.0\n",
    "pcw-mc-01/littlefs.bin": b"PCW image".ljust(LITTLEFS_SIZE, b"\xff"),
}


def _bundle_files(overrides=None):
    """Apply content overrides before hashing. Mutate the result to test corruption."""
    files = _BUNDLE_CONTENTS.copy()
    files.update(overrides or {})
    files["checksums.json"] = json.dumps(
        {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    ).encode()
    return files


def _zip_bytes(entries: Iterable[tuple[str | zipfile.ZipInfo, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


_VALID_BUNDLE = _zip_bytes(_bundle_files().items())


class _Response(io.BytesIO):
    def getheader(self, name: str) -> str:
        return str(len(self.getvalue()))


def _mock_download(mocker, data: bytes = _VALID_BUNDLE) -> _Response:
    """Fake HTTP opening while exercising the real download stream."""
    response = _Response(data)
    mocker.patch.object(flash_mod, "http_get", return_value=response)
    return response


def _invalid_bundle(case: str) -> bytes:
    """Malformed archives that must never reach erase/write."""
    if case == "invalid zip":
        return b"not a zip"
    files = _bundle_files()
    if case == "duplicate image":
        with pytest.warns(UserWarning, match="Duplicate name"):
            return _zip_bytes([*files.items(), ("firmware.bin", b"duplicate")])
    if case == "multiple bundles":
        return _zip_bytes(
            [*files.items(), *(("other/" + n, b) for n, b in files.items())]
        )
    if case == "invalid version":
        files = _bundle_files({"fluidnc_version.txt": b"\xff"})
    elif case == "blank version":
        files = _bundle_files({"fluidnc_version.txt": b" \n"})
    elif case == "missing manifest":
        del files["checksums.json"]
    elif case == "invalid manifest":
        files["checksums.json"] = b"[]"
    elif case == "modified application":
        files["firmware.bin"] = b"modified"
    elif case == "split folders":
        files["other/firmware.bin"] = files.pop("firmware.bin")
    elif case == "directory image":
        files["firmware.bin/"] = files.pop("firmware.bin")
    elif case == "symlink image":
        entry = zipfile.ZipInfo("firmware.bin")
        entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        data = files.pop("firmware.bin")
        return _zip_bytes([*files.items(), (entry, data)])
    return _zip_bytes(files.items())


@pytest.mark.parametrize(
    "case,message",
    [
        ("directory image", "firmware.bin missing"),
        ("symlink image", "regular file"),
        ("split folders", "firmware.bin missing"),
        ("duplicate image", "Duplicate file"),
        ("multiple bundles", "Multiple firmware bundles"),
        ("invalid zip", "zip file"),
        ("invalid version", "utf-8"),
        ("blank version", "Missing FluidNC version"),
        ("missing manifest", "checksums.json"),
        ("invalid manifest", "Invalid checksums"),
        ("modified application", "SHA-256"),
    ],
)
def test_regression_flash_invalid_bundle_never_erases_or_writes(
    mocker, esptool, case, message
):
    response = _mock_download(mocker, _invalid_bundle(case))

    result = runner.invoke(app, ["--port", "fake-port", "--erase"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Could not prepare firmware bundle" in result.output
    assert message in result.output
    assert "Done" not in result.output
    assert response.closed
    esptool.assert_not_called()


def test_regression_flash_http_error_closes_response_before_exiting(mocker, esptool):
    body = io.BytesIO(b"unavailable")
    error = HTTPError(flash_mod.FIRMWARE_URL, 503, "unavailable", Message(), body)
    mocker.patch.object(flash_mod, "http_get", side_effect=error)

    result = runner.invoke(app, ["--port", "fake-port", "--erase"])

    assert result.exit_code == 1
    assert "Download failed" in result.output
    assert body.closed
    esptool.assert_not_called()


@pytest.mark.parametrize(
    "name,limit",
    [
        ("bootloader.bin", 0x7000),
        ("partitions.bin", 0x1000),
        ("boot_app0.bin", 0x2000),
        ("firmware.bin", 0x1E0000),
        ("pcw-mc-01/littlefs.bin", LITTLEFS_SIZE),
    ],
)
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "oversize"])
def test_invalid_image_size_with_matching_hash_never_erases(
    mocker, esptool, usb_ports, name, limit, empty
):
    usb_ports.return_value = [_usb_port("COM7", 0x10C4, 0xEA60)]
    files = _bundle_files({name: b"" if empty else bytes(limit + 1)})
    _mock_download(mocker, _zip_bytes(files.items()))
    result = runner.invoke(app, ["--erase"])
    assert result.exit_code == 1
    assert (f"{name} is empty" if empty else name) in result.output
    esptool.assert_not_called()


@pytest.mark.parametrize(
    "table,message",
    [
        (b"!", "partitions.bin"),
        (flash_table() + b"!" * 32, "partitions.bin"),
        pytest.param(
            checksummed_table(flash_table(), after_md5=bytes(32)),
            "Unexpected data after partition table checksum",
            id="bad-padding",
        ),
        (flash_table(fs_label=b"custom"), "Invalid LittleFS partition label"),
        (flash_table(app_size=0x1000), "firmware.bin"),
        (flash_table(fs_size=0x30000), "Overlapping"),
        pytest.param(
            checksummed_table(upstream_table()),
            "Missing core dump partition",
            id="unsplit-filesystem",
        ),
    ],
)
def test_local_bundle_respects_partition_table_before_erase(
    mocker, esptool, tmp_path, table, message
):
    files = _bundle_files({"partitions.bin": table, "firmware.bin": b"x" * 0x1001})
    bundle = tmp_path / "fluidnc.zip"
    bundle.write_bytes(_zip_bytes(files.items()))
    download = mocker.patch.object(flash_mod, "http_get")

    result = runner.invoke(app, ["--port", "COM12", "--bundle", str(bundle), "--erase"])

    assert result.exit_code == 1
    assert message in result.output
    download.assert_not_called()
    esptool.assert_not_called()


@settings(max_examples=30)
@given(
    folders=st.lists(
        st.text(alphabet="abcXYZ09固件", min_size=1, max_size=8), max_size=3
    ),
    images=st.lists(st.binary(min_size=1, max_size=64), min_size=4, max_size=4),
)
def test_flash_preserves_image_bytes_offsets_and_uv_options(folders, images):
    prefix = "/".join([*folders, ""])
    bootloader, app0, firmware, filesystem = images
    images = [
        bootloader,
        flash_table(),
        app0,
        firmware,
        filesystem.ljust(LITTLEFS_SIZE, b"\xff"),
    ]
    members = [*_IMAGE_NAMES[:-1], "mks-dlc32/littlefs.bin"]
    files = _bundle_files(dict(zip(members, images, strict=True)))
    response = _Response(_zip_bytes((prefix + n, b) for n, b in files.items()))

    def check(cmd, on_line):
        assert callable(on_line)
        assert [p.read_bytes() for p in _image_paths(cmd)] == images

    with (
        patch.object(flash_mod, "http_get", return_value=response),
        patch.object(flash_mod, "_run_esptool", side_effect=check) as process,
    ):
        result = runner.invoke(app, ["--port", "fake-port"])

    assert result.exit_code == 0, result.output
    process.assert_called_once()
    cmd = process.call_args.args[0]
    assert not any(p.exists() for p in _image_paths(cmd))
    assert cmd[:7] == [
        "uv",
        "run",
        "--no-project",
        "--with",
        "esptool>=4,<5",
        "python",
        "-c",
    ]
    assert cmd[8 : -2 * len(_IMAGE_NAMES)] == [
        "--chip", "esp32", "--port", "fake-port", "--baud", "115200",
        "--before", "default_reset", "--after", "hard_reset",
        "write_flash", "-z",
        "--flash_mode", "dio", "--flash_freq", "80m", "--flash_size", "detect",
    ]  # fmt: skip


def test_flash_rejects_version_outside_the_bundle_folder(mocker):
    files = _bundle_files()
    del files["fluidnc_version.txt"]
    entries = [("bundle/" + name, data) for name, data in files.items()]
    entries.append(("fluidnc_version.txt", b"wrong"))
    _mock_download(mocker, _zip_bytes(entries))

    result = runner.invoke(app, ["--dry-run"])

    assert result.exit_code == 1
    assert "fluidnc_version.txt missing" in result.output


@pytest.mark.parametrize("mode", [0, stat.S_IFREG | 0o644])
def test_flash_accepts_builder_and_unix_regular_file_attributes(mocker, mode):
    files = _bundle_files()
    info = zipfile.ZipInfo("firmware.bin")
    info.create_system = 3
    info.external_attr = (mode | 0o644) << 16
    image = files.pop("firmware.bin")
    _mock_download(mocker, _zip_bytes([*files.items(), (info, image)]))

    result = runner.invoke(app, ["--port", "fake-port", "--dry-run"])

    assert result.exit_code == 0


@pytest.mark.parametrize(
    "error", [TimeoutError("timeout"), IncompleteRead(b"partial", 10)]
)
def test_flash_read_failure_closes_response_and_never_erases(mocker, esptool, error):
    response = _mock_download(mocker)
    mocker.patch.object(response, "read", side_effect=error)

    result = runner.invoke(app, ["--port", "fake-port", "--erase"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Download failed" in result.output
    assert response.closed
    esptool.assert_not_called()


def test_flash_local_write_failure_never_erases(mocker, esptool):
    _mock_download(mocker)
    mocker.patch.object(Path, "write_bytes", side_effect=OSError("disk full"))

    result = runner.invoke(app, ["--port", "fake-port", "--erase"])

    assert result.exit_code == 1
    assert "Could not prepare firmware bundle: disk full" in result.output
    esptool.assert_not_called()


def test_flash_corrupt_image_crc_never_erases(mocker, esptool):
    archive = _zip_bytes(_bundle_files({"firmware.bin": b"unique-image"}).items())
    _mock_download(mocker, archive.replace(b"unique-image", b"broken-image", 1))

    result = runner.invoke(app, ["--port", "fake-port", "--erase"])

    assert result.exit_code == 1
    assert "Could not prepare firmware bundle" in result.output
    esptool.assert_not_called()


@pytest.mark.parametrize("erase", [False, True])
def test_flash_failure_shows_power_hint_without_retry(mocker, esptool, erase):
    _mock_download(mocker)
    esptool.side_effect = subprocess.CalledProcessError(2, "uv")

    result = runner.invoke(
        app, ["--port", "fake-port", *(["--erase"] if erase else [])]
    )

    assert result.exit_code == 2
    esptool.assert_called_once()
    assert ("--erase-all" in esptool.call_args.args[0]) == erase
    assert "Flashing failed" in result.output
    assert "12 V power adaptor" in result.output
    assert "Done" not in result.output


# ---------- dry run ----------


@pytest.mark.parametrize("port_args", [[], ["--port", "COM12"]])
@pytest.mark.parametrize("erase", [False, True])
def test_flash_dry_run_previews_images_without_using_board(
    mocker, esptool, usb_ports, port_args, erase
):
    _mock_download(mocker)
    write = mocker.patch.object(Path, "write_bytes")

    result = runner.invoke(
        app, ["--dry-run", *port_args, *(["--erase"] if erase else [])]
    )

    assert result.exit_code == 0
    assert "Dry run" in result.output
    assert "no board required" in result.output
    assert "[1/2] Downloading firmware" in result.output
    assert "[2/2] Preview" in result.output
    assert "Preview complete. The board was not changed." in result.output
    assert "Flashing replaces" not in result.output
    assert result.output.count("firmware.bin") == 1
    assert "one filesystem" in result.output
    for board in flash_mod.BOARD_NAMES:
        assert f"{board}/littlefs.bin" in result.output
    assert ("would erase the chip" in result.output) is erase
    flash_mod.http_get.assert_called_once_with(flash_mod.FIRMWARE_URL)
    usb_ports.assert_not_called()
    write.assert_not_called()
    esptool.assert_not_called()


# ---------- board profiles ----------


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "board,alias,port",
    [
        ("mks-dlc32", "mks", _usb_port("COM12")),
        ("mks-dlc32", "mks", _usb_port("/dev/cu.usbserial-A")),
        ("pcw-mc-01", "pcw", _usb_port("COM7", 0x10C4, 0xEA60)),
        ("pcw-mc-01", "pcw", _usb_port("/dev/ttyUSB0", 0x10C4, 0xEA60)),
    ],
    ids=["mks-windows", "mks-macos", "pcw-windows", "pcw-linux"],
)
def test_flash_stages_only_images_for_the_selected_board(
    mocker, usb_ports, esptool, tmp_path, board, alias, port, explicit, local
):
    usb_ports.return_value = [port]
    serial = mocker.patch.object(grbl_serial, "Serial")
    _mock_download(mocker)
    root = tmp_path / "固件 files"
    root.mkdir()
    mocker.patch.object(flash_mod.tempfile, "tempdir", str(root))
    args = ["--port", port.device, "--board", alias] if explicit else []
    if local:
        bundle = tmp_path / "固件 bundle.zip"
        bundle.write_bytes(_VALID_BUNDLE)
        args.extend(["--bundle", str(bundle)])

    def check(cmd, on_line):
        assert cmd[cmd.index("--port") + 1] == port.device
        for path in _image_paths(cmd):
            assert path.is_relative_to(root)
            name = f"{board}/littlefs.bin" if path.name == "littlefs.bin" else path.name
            assert path.read_bytes() == _BUNDLE_CONTENTS[name]

    esptool.side_effect = check
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert flash_mod.BOARD_NAMES[board] in result.output
    assert "physiclaw testdrive" in result.output
    assert (f"physiclaw testdrive --port {port.device}" in result.output) == explicit
    assert (f"USB serial port found: {port.device}" in result.output) != explicit
    assert "Flashing replaces" not in result.output
    esptool.assert_called_once()
    serial.assert_not_called()
    assert flash_mod.http_get.call_count == (0 if local else 1)
    assert not list(root.iterdir())


@pytest.mark.parametrize("board", ["pcw-mc-01", "mks-dlc32"])
def test_board_dry_run_skips_usb(mocker, esptool, usb_ports, board):
    _mock_download(mocker)
    result = runner.invoke(app, ["--board", board, "--dry-run", "--erase"])
    assert result.exit_code == 0, result.output
    assert flash_mod.BOARD_NAMES[board] in result.output
    assert f"{board}/littlefs.bin" in result.output
    assert result.output.count("littlefs.bin") == 1
    usb_ports.assert_not_called()
    esptool.assert_not_called()


@pytest.mark.parametrize(
    ("port", "args", "message"),
    [
        (_usb_port("COM5", 0x10C4, 0xEA60), ["--board", "mks"], "conflicts"),
        (_usb_port("COM6"), ["--board", "pcw-mc-01", "--port", "COM6"], "conflicts"),
        (_usb_port("COM7", 0x0403, 0x6001), [], "Unrecognized USB"),
        (_usb_port("COM7"), ["--port", "unlisted"], "Unrecognized USB"),
        (_usb_port("COM7"), ["--board", "typo"], "--board"),
    ],
)
def test_wrong_or_unknown_profile_fails_before_download(
    mocker, esptool, usb_ports, port, args, message
):
    usb_ports.return_value = [port]
    download = mocker.patch.object(flash_mod, "http_get")
    result = runner.invoke(app, [*args, "--erase"])
    assert result.exit_code != 0
    assert message in typer.unstyle(result.output)
    download.assert_not_called()
    esptool.assert_not_called()


@pytest.mark.parametrize("port", ["", "   "])
def test_explicit_blank_port_cannot_trigger_auto_detection(
    mocker, esptool, usb_ports, port
):
    download = mocker.patch.object(flash_mod, "http_get")
    usb_ports.return_value = [_usb_port("COM7")]
    result = runner.invoke(app, ["--port", port, "--erase"])
    assert result.exit_code == 2
    assert "--port" in typer.unstyle(result.output)
    usb_ports.assert_not_called()
    download.assert_not_called()
    esptool.assert_not_called()


def test_explicit_profile_allows_unknown_adapter(mocker, esptool, usb_ports):
    usb_ports.return_value = [_usb_port("COM8", 0x0403, 0x6001)]
    _mock_download(mocker)
    result = runner.invoke(app, ["--board", "pcw"])
    assert result.exit_code == 0, result.output
    assert "PCW-MC-01" in result.output
    esptool.assert_called_once()


@pytest.mark.parametrize("args", [[], ["--port", "COM12"]])
def test_usb_enumeration_error_stops_before_download(mocker, usb_ports, esptool, args):
    usb_ports.side_effect = PermissionError("USB access denied")
    download = mocker.patch.object(flash_mod, "http_get")
    result = runner.invoke(app, [*args, "--board", "pcw", "--erase"])
    assert result.exit_code == 1
    assert "Could not list serial ports: USB access denied" in result.output
    download.assert_not_called()
    esptool.assert_not_called()


@pytest.mark.parametrize(
    "device,alias",
    [
        ("COM12", "com12"),
        ("COM12", r"\\.\COM12"),
        ("COM12", r"\\?\COM12"),
        pytest.param(
            "/dev/cu.usbserial-110",
            "/dev/tty.usbserial-110",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="POSIX device path"
            ),
        ),
    ],
)
def test_serial_aliases_preserve_board_detection_and_conflict_checks(
    mocker, usb_ports, esptool, device, alias
):
    usb_ports.return_value = [_usb_port(device, 0x10C4, 0xEA60)]
    _mock_download(mocker)
    result = runner.invoke(app, ["--port", alias, "--board", "mks", "--erase"])
    assert result.exit_code == 1
    assert "conflicts" in result.output
    flash_mod.http_get.assert_not_called()
    esptool.assert_not_called()

    result = runner.invoke(app, ["--port", alias])
    assert result.exit_code == 0, result.output
    assert "PCW-MC-01" in result.output
    if device == "COM12":
        assert "physiclaw testdrive --port COM12" in result.output


def test_linux_serial_by_id_links_keep_the_selected_port(usb_ports, tmp_path):
    device = tmp_path / "ttyUSB0"
    device.touch()
    alias = tmp_path / "serial/by-id/USB bridge"
    alias.parent.mkdir(parents=True)
    symlink_to(alias, device)
    usb_ports.return_value = [_usb_port(str(device))]
    assert flash_mod._select_target(str(alias), None) == (str(alias), "mks-dlc32")


@pytest.mark.parametrize("board", ["mks-dlc32", "pcw-mc-01"])
@pytest.mark.parametrize(
    "case, message",
    [
        ("missing image", "littlefs.bin missing"),
        ("missing config", "config.yaml missing"),
        ("wrong board", "does not match"),
        ("duplicate label", "does not match"),
        ("swapped image", "SHA-256"),
        ("short image", "does not fit"),
    ],
)
def test_invalid_profile_never_reaches_erase(
    mocker, esptool, usb_ports, board, case, message
):
    usb_ports.return_value = [
        _usb_port("COM7", 0x10C4, 0xEA60) if board == "pcw-mc-01" else _usb_port("COM7")
    ]
    config = f"{board}/config.yaml"
    image = f"{board}/littlefs.bin"
    files = _bundle_files()
    if case == "missing image":
        files["littlefs.bin"] = files.pop(image)  # Never fall back to a flat image.
    elif case == "missing config":
        del files[config]
    elif case == "wrong board":
        files = _bundle_files({config: b"board: wrong board\n"})
    elif case == "duplicate label":
        files = _bundle_files({config: files[config] + b"board : Other\n"})
    elif case == "swapped image":
        other = "mks-dlc32" if board == "pcw-mc-01" else "pcw-mc-01"
        files[image] = files[f"{other}/littlefs.bin"]
    elif case == "short image":
        files = _bundle_files({image: bytes(LITTLEFS_SIZE - 1)})

    _mock_download(mocker, _zip_bytes(files.items()))
    result = runner.invoke(app, ["--erase"])
    assert result.exit_code == 1
    assert message in result.output
    esptool.assert_not_called()


# ---------- port detection ----------


@pytest.mark.parametrize(
    "ports, messages",
    [
        (
            [],
            [
                "No USB serial port detected.",
                "Check the 12 V power supply, USB data cable, and CH340 or CP210x driver.",
            ],
        ),
        (
            ["COM12", "COM13"],
            [
                "Multiple USB serial ports detected.",
                "Add the control board's port to your command.",
                "--port COM12",
                "--port COM13",
            ],
        ),
    ],
    ids=["missing-port", "multiple-ports"],
)
@pytest.mark.parametrize("erase", [False, True])
def test_flash_port_selection_failure_stops_before_download(
    mocker, esptool, usb_ports, ports, messages, erase
):
    download = mocker.patch.object(flash_mod, "http_get")
    usb_ports.return_value = [_usb_port(p) for p in ports]

    result = runner.invoke(app, ["--erase"] if erase else [])

    assert result.exit_code == 1
    for message in messages:
        assert message in result.output
    assert "physiclaw flash" not in result.output
    assert "Downloading firmware" not in result.output
    assert "Flashing firmware" not in result.output
    download.assert_not_called()
    esptool.assert_not_called()


@pytest.mark.parametrize("erase", [False, True])
def test_flash_detects_board_before_downloading_and_flashing(
    mocker, esptool, usb_ports, erase
):
    _mock_download(mocker)
    calls = mocker.Mock()
    usb_ports.return_value = [_usb_port("/dev/cu.usbserial-A")]
    calls.attach_mock(usb_ports, "detect")
    calls.attach_mock(flash_mod.http_get, "download")
    calls.attach_mock(esptool, "flash")

    result = runner.invoke(app, ["--erase"] if erase else [])

    assert result.exit_code == 0
    assert [call[0] for call in calls.mock_calls] == ["detect", "download", "flash"]
    cmd = esptool.call_args.args[0]
    assert "write_flash" in cmd
    assert "erase_flash" not in cmd
    assert ("--erase-all" in cmd) == erase
    _image_paths(cmd)
    stages = [
        "[1/3] Finding control board",
        "USB serial port found: /dev/cu.usbserial-A",
        "[2/3] Downloading firmware",
        "Firmware: FluidNC v9.9.9",
        "[3/3] Erasing chip and flashing firmware"
        if erase
        else "[3/3] Flashing firmware",
        "Done",
    ]
    positions = [result.output.index(stage) for stage in stages]
    assert positions == sorted(positions)


def test_flash_explicit_port_bypasses_auto_detection(mocker, esptool):
    _mock_download(mocker)
    detect = mocker.patch.object(flash_mod, "_detect_port")

    result = runner.invoke(app, ["--port", "COM12"])

    assert result.exit_code == 0
    assert "Using port: COM12 (--port)" in result.output
    assert "USB serial port found" not in result.output
    detect.assert_not_called()
    cmd = esptool.call_args.args[0]
    assert cmd[cmd.index("--port") + 1] == "COM12"


# ---------- bundle fetch ----------


def test_flash_download_failure_exits_nonzero(mocker) -> None:
    mocker.patch.object(flash_mod, "http_get", side_effect=URLError("boom"))

    result = runner.invoke(app, ["--port", "/dev/cu.usbserial-X", "--dry-run"])

    assert result.exit_code == 1
    assert "Download failed" in result.output
    assert flash_mod.FIRMWARE_URL in result.output


def test_flat_download_explains_how_to_use_a_local_build(mocker):
    _mock_download(mocker, _zip_bytes((name, b"image") for name in _IMAGE_NAMES))
    result = runner.invoke(app, ["--dry-run"])
    assert result.exit_code == 1
    assert "make firmware" in result.output
    assert "--bundle firmware/output/fluidnc.zip" in result.output


@pytest.mark.parametrize("board", ["mks-dlc32", "pcw-mc-01"])
def test_local_preview_validates_both_boards_without_usb_or_download(
    mocker, esptool, tmp_path, usb_ports, board
) -> None:
    files = _bundle_files()
    missing = f"{board}/littlefs.bin"
    del files[missing]
    bundle = tmp_path / "fluidnc.zip"
    bundle.write_bytes(_zip_bytes(files.items()))
    download = mocker.patch.object(flash_mod, "http_get")

    args = ["--bundle", str(bundle), "--dry-run"]
    result = runner.invoke(app, args)

    assert result.exit_code == 1
    assert f"{missing} missing from the firmware bundle" in result.output
    other = "mks" if board == "pcw-mc-01" else "pcw"
    assert runner.invoke(app, [*args, "--board", other]).exit_code == 0
    usb_ports.assert_not_called()
    download.assert_not_called()
    esptool.assert_not_called()


@pytest.mark.parametrize("prefix", ["", "wrapper-folder/"])
def test_flash_reports_version_with_or_without_wrapper(mocker, prefix):
    _mock_download(
        mocker, _zip_bytes((prefix + n, b) for n, b in _bundle_files().items())
    )

    result = runner.invoke(app, ["--dry-run"])

    assert result.exit_code == 0
    assert "firmware.bin" in result.output
    assert "Firmware: FluidNC v9.9.9" in result.output


# ---------- flashing ----------


def test_flash_missing_uv_exits_nonzero(mocker) -> None:
    _mock_download(mocker)
    mocker.patch.object(flash_mod, "_run_esptool", side_effect=FileNotFoundError())

    result = runner.invoke(app, ["--port", "/dev/cu.usbserial-X"])

    assert result.exit_code == 1
    assert "`uv` not found" in result.output


def _run_generated_script(mocker, main):
    """Run the generated child code with a fake esptool, preserving exit semantics."""
    mocker.patch.dict(sys.modules, {"esptool": SimpleNamespace(main=main)})

    def run(cmd, on_line):
        mocker.patch.object(sys, "argv", ["esptool", *cmd[8:]])
        output = io.StringIO()
        try:
            with redirect_stdout(output), redirect_stderr(output):
                exec(compile(cmd[7], "<esptool launch>", "exec"), {})
        except SystemExit as error:
            raise subprocess.CalledProcessError(
                error.code
                if isinstance(error.code, int)
                else int(error.code is not None),
                cmd,
                output=output.getvalue(),
            ) from error
        finally:
            for line in output.getvalue().splitlines():
                on_line(line)

    return mocker.patch.object(flash_mod, "_run_esptool", side_effect=run)


def test_flash_generated_child_forwards_esptool_arguments(mocker):
    _mock_download(mocker)
    main = mocker.Mock()
    process = _run_generated_script(mocker, main)

    result = runner.invoke(app, ["--port", "fake-port"])

    assert result.exit_code == 0
    main.assert_called_once_with(process.call_args.args[0][8:])


@pytest.mark.parametrize(
    ("error", "exit_code", "message"),
    [
        (RuntimeError("synthetic failure"), 1, "esptool: synthetic failure"),
        (SystemExit(7), 7, "Flashing failed"),
    ],
)
def test_flash_generated_child_preserves_failures(mocker, error, exit_code, message):
    _mock_download(mocker)
    main = mocker.Mock(side_effect=error)
    _run_generated_script(mocker, main)

    result = runner.invoke(app, ["--port", "fake-port"])

    assert result.exit_code == exit_code
    assert message in result.output
    assert "Traceback" not in result.output
    assert "Done" not in result.output


# ---------- terminal and platform portability ----------


@pytest.mark.parametrize(
    "encoding,tty,native_color,env,colored",
    [
        pytest.param("utf-8", True, True, {}, True, id="unicode-console"),
        pytest.param("ascii", True, True, {}, True, id="ascii-console"),
        pytest.param("cp1252", True, True, {}, True, id="western-windows"),
        pytest.param("gbk", True, True, {}, True, id="chinese-windows"),
        pytest.param("utf-8", True, False, {}, False, id="no-vt-support"),
        pytest.param("ascii", False, True, {}, False, id="redirected-output"),
        pytest.param("utf-8", True, True, {"NO_COLOR": ""}, False, id="no-color"),
        pytest.param("utf-8", True, True, {"TERM": "dumb"}, False, id="dumb-terminal"),
    ],
)
def test_flash_runs_with_portable_terminal_output(
    mocker, monkeypatch, encoding, tty, native_color, env, colored
):

    _mock_download(mocker)
    process = mocker.patch.object(
        flash_mod, "_run_esptool", side_effect=_replay_esptool
    )
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    for name in ("NO_COLOR", "PHYSICLAW_LOG_FORMAT", "PHYSICLAW_LOG_COMPONENTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    mocker.patch.object(platform, "enable_terminal_color", return_value=native_color)
    stdout = Console(encoding, tty=tty)
    stderr = Console(encoding, tty=tty)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    flash_mod.flash(port="COM12")

    process.assert_called_once()
    assert stderr.getvalue() == ""
    assert "Done" in stdout.getvalue()
    assert "physiclaw testdrive" in stdout.getvalue()
    assert stdout.getvalue().count("verified") == 5
    assert ("\x1b[" in stdout.getvalue()) is colored
    assert "PhysiClaw" in stdout.getvalue()


@pytest.mark.parametrize("verbose", [False, True])
def test_flash_summarizes_esptool_unless_verbose_is_requested(mocker, verbose):
    _mock_download(mocker)
    mocker.patch.object(flash_mod, "_run_esptool", side_effect=_replay_esptool)

    result = runner.invoke(
        app, ["--port", "COM12", *(["--verbose"] if verbose else [])]
    )

    assert result.exit_code == 0, result.output
    assert "Done" in result.output
    if verbose:
        assert "Installed 13 packages" in result.output
        assert "MAC: f4:2d:c9:b9:68:d4" in result.output
        assert result.output.count("Hash of data verified.") == 5
    else:
        assert "Chip: ESP32-D0WD (revision v1.1)" in result.output
        assert "Flash: 8MB" in result.output
        assert "Firmware verified · 60.9s" in result.output
        assert result.output.count("verified") == 5
        for noise in ("Installed 13 packages", "MAC:", "Compressed", "0x000", "stub"):
            assert noise not in result.output
        assert "Firmware: 26%" in result.output
        assert "Firmware: 12%" not in result.output


def test_flash_keeps_warnings_and_failure_reason_without_claiming_success(mocker):
    _mock_download(mocker)

    def fail(cmd, on_line):
        on_line("WARNING: Lost connection, retrying...")
        on_line("Writing at 0x10000... (51 %)")
        raise subprocess.CalledProcessError(
            2, cmd, output="esptool: MD5 of file does not match data in flash!"
        )

    mocker.patch.object(flash_mod, "_run_esptool", side_effect=fail)
    result = runner.invoke(app, ["--port", "COM12"])

    assert result.exit_code == 2
    assert "Lost connection, retrying" in result.output
    assert "MD5 of file does not match" in result.output
    assert "Add --verbose to your command" in result.output
    assert "verified" not in result.output and "Done" not in result.output


def test_esptool_runner_streams_both_channels_before_child_exits(tmp_path):
    ack = tmp_path / "确认 progress.txt"
    # The child cannot complete until the parent has rendered its first line.
    # This catches accidental buffering of the entire flash operation.
    script = """
import sys, time
from pathlib import Path
print('Chip is ESP32')
deadline = time.monotonic() + 60
while not Path(sys.argv[1]).exists():
    if time.monotonic() > deadline:
        sys.exit(9)
    time.sleep(0.01)
sys.stdout.write('Writing at 0x10000... (51 %)\\rfinal partial line')
sys.stdout.flush()
sys.stderr.write('\\nWARNING: 固件 sample\\n')
"""
    lines = []

    def receive(line):
        lines.append(line)
        ack.touch()

    flash_mod._run_esptool([sys.executable, "-c", script, str(ack)], receive)

    assert lines == [
        "Chip is ESP32",
        "Writing at 0x10000... (51 %)",
        "final partial line",
        "WARNING: 固件 sample",
    ]


def test_esptool_runner_retains_bounded_diagnostics_and_exit_code():
    lines: list[str] = []
    script = (
        "import sys; [print(f'line {i}') for i in range(30)]; "
        "sys.stderr.buffer.write(b'failure: \\xff\\n'); sys.exit(7)"
    )

    with pytest.raises(subprocess.CalledProcessError) as error:
        flash_mod._run_esptool([sys.executable, "-c", script], lines.append)

    assert error.value.returncode == 7
    assert len(lines) == 31
    assert len(error.value.output.splitlines()) == 12
    assert error.value.output.endswith("failure: \ufffd")


@pytest.mark.parametrize("slow_exit", [False, True])
def test_esptool_runner_stops_and_reaps_child_on_interruption(mocker, slow_exit):
    process = mocker.MagicMock()
    process.__enter__.return_value = process
    process.stdout = iter(["Chip is ESP32\n"])
    process.wait.side_effect = (
        [subprocess.TimeoutExpired("uv", 3), 0] if slow_exit else [0]
    )
    mocker.patch.object(flash_mod.subprocess, "Popen", return_value=process)

    with pytest.raises(KeyboardInterrupt):
        flash_mod._run_esptool(["uv"], mocker.Mock(side_effect=KeyboardInterrupt))

    process.terminate.assert_called_once()
    assert process.kill.call_count == int(slow_exit)
    process.wait.assert_any_call(timeout=3)
