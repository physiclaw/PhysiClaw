"""Boot the actual packaged application with Espressif's Xtensa QEMU."""

import hashlib
import json
import os
import select
import subprocess
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import IO

import pytest

from firmware.esp32.bundle import (
    BOARD_NAMES,
    FLASH_OFFSETS,
    FLASH_SIZE,
    MKS,
    OUTPUT,
    PCW,
    build_littlefs,
    check_build,
    config_path,
    package_version,
    read_config,
)

QEMU = os.getenv("ESP32_QEMU")
VERSION = package_version()
BANNER = b"Grbl 1.1 [Paw]\r\n"
TEST_LABEL = "Bench rig A"
PROFILE_IDLE_MS = 600_000
MAX_IDLE_MS = 2**32 - 1


def _read_until(port: IO[bytes], suffix: bytes, seconds: float = 3) -> bytes:
    data = bytearray()
    deadline = time.monotonic() + seconds
    while not data.endswith(suffix) and len(data) < 4096:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([port], [], [], remaining)[0]:
            break
        chunk = os.read(port.fileno(), 1024)
        if not chunk:
            break
        data.extend(chunk)
    assert data.endswith(suffix), bytes(data[-512:])
    return bytes(data)


def _test_profile(yaml: bytes, board: str, profile: str) -> bytes:
    match profile:
        case "renamed":
            return yaml.replace(BOARD_NAMES[board].encode(), TEST_LABEL.encode())
        case "conflict":
            # Assign a protected startup pin to another signal.
            if board == MKS:
                return yaml.replace(b"gpio.16", b"gpio.27")
            return yaml.replace(b"gpio.32", b"gpio.33").replace(b"gpio.13", b"gpio.32")
        case "remapped":
            return yaml.replace(b"gpio.27", b"gpio.33")
        case "cartesian":
            return (
                yaml.replace(b"  CoreXY:", b"  Cartesian:")
                .replace(b"    x_scaler: 1.0\n", b"")
                .replace(b"steps_per_mm: 80.0", b"steps_per_mm: 40.0", 1)
            )
        case "max_idle":
            return yaml.replace(
                f"idle_ms: {PROFILE_IDLE_MS}".encode(),
                f"idle_ms: {MAX_IDLE_MS}".encode(),
            )
        case "default_idle":
            return yaml.replace(f"  idle_ms: {PROFILE_IDLE_MS}\n".encode(), b"")
        case "coil_limits" | "invalid_limit":
            contact = b"300" if profile == "coil_limits" else b"0"
            return yaml.replace(b"max_strike_ms: 6000", b"max_strike_ms: 150").replace(
                b"max_contact_ms: 30000", b"max_contact_ms: " + contact
            )
        case "invalid":
            return yaml + b"\nstepping:\n  engine: RMT\n"  # Duplicate mapping
        case _:
            raise ValueError(profile)


@pytest.fixture(scope="module")
def packaged_images() -> dict[str, bytes]:
    with zipfile.ZipFile(OUTPUT) as bundle:
        checksums = json.loads(bundle.read("checksums.json"))
        images = {name: bundle.read(name) for name in checksums}
    for name, data in images.items():
        assert hashlib.sha256(data).hexdigest() == checksums[name]
    check_build(images, VERSION)
    for board, label in BOARD_NAMES.items():
        assert images[f"{board}/config.yaml"] == read_config(board), (
            f"Rebuild Paw after editing {config_path(board)}"
        )
        assert label.encode() not in images["firmware.bin"], (
            "Board label embedded in firmware"
        )
    return images


@pytest.fixture
def flash_image(
    packaged_images: dict[str, bytes], board: str, profile: str
) -> bytearray:
    # Only the disposable filesystem varies across tests.
    images = packaged_images.copy()
    images["littlefs.bin"] = images[f"{board}/littlefs.bin"]
    if profile not in {"stock", "missing_i2s"}:
        yaml = images[f"{board}/config.yaml"]
        images["littlefs.bin"] = build_littlefs(_test_profile(yaml, board, profile))
    flash = bytearray(b"\xff") * FLASH_SIZE
    for name, offset in FLASH_OFFSETS.items():
        image = images[name]
        flash[offset : offset + len(image)] = image
    return flash


@pytest.fixture
def qemu_serial(
    tmp_path: Path, flash_image: bytearray, revision: int, profile: str
) -> Iterator[tuple[IO[bytes], IO[bytes]]]:
    assert QEMU
    (tmp_path / "flash.bin").write_bytes(flash_image)
    # QEMU models the revision via two bits in a temporary eFuse file.
    bits = (1 << 111) | ((revision == 3) << 180)
    if profile == "missing_i2s":
        # QEMU has no I²S peripheral. A nonzero MAC must prevent GPIO fallback.
        bits |= 1 << 32
    (tmp_path / "efuse.bin").write_bytes(bits.to_bytes(124, "little"))
    command = [
        QEMU,
        "-machine",
        "esp32",
        # Run timer deadlines on guest time. Host scheduling and translation
        # pauses can otherwise look like multi-millisecond interrupt stalls.
        "-icount",
        "shift=3,align=off,sleep=on",
        "-nographic",
        "-monitor",
        "none",
        "-serial",
        "stdio",
        "-nic",
        "none",
        "-drive",
        "file=flash.bin,if=mtd,format=raw",
        "-drive",
        "file=efuse.bin,if=none,id=efuse,format=raw",
        "-global",
        "driver=nvram.esp32.efuse,property=drive,value=efuse",
    ]
    with subprocess.Popen(
        command, cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
    ) as process:
        try:
            assert process.stdout and process.stdin
            rx, tx = process.stdout, process.stdin
            _read_until(rx, BANNER, seconds=10)
            yield rx, tx
        finally:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.parametrize("board", [MKS, PCW])
def test_simulator_rejects_protected_pin_conflicts(
    board: str, simulator_binary: Path, tmp_path: Path
) -> None:
    profile = tmp_path / "config.yaml"
    profile.write_bytes(
        _test_profile(config_path(board).read_bytes(), board, "conflict")
    )
    result = subprocess.run(
        [simulator_binary, profile], input=b"M3S1000\n", capture_output=True, timeout=5
    )
    assert result.returncode == 1
    assert b"conflicting pin assignments" in result.stderr
    assert result.stdout == b""


@pytest.mark.skipif(not QEMU, reason="set ESP32_QEMU to Espressif qemu-system-xtensa")
@pytest.mark.parametrize(
    ("board", "revision", "profile"),
    [
        (board, 3, profile)
        for profile in (
            "stock",
            "cartesian",
            "renamed",
            "max_idle",
            "default_idle",
            "coil_limits",
            "invalid_limit",
            "conflict",
            "invalid",
        )
        for board in (MKS, PCW)
    ]
    + [(MKS, 1, "stock"), (MKS, 3, "missing_i2s"), (PCW, 3, "remapped")],
)
def test_packaged_esp32_boot(
    board: str, profile: str, qemu_serial: tuple[IO[bytes], IO[bytes]]
) -> None:
    rx, tx = qemu_serial

    def exchange(line: str, suffix: bytes = b"\r\n") -> str:
        tx.write(line.encode() + (b"" if line == "?" else b"\n"))
        reply = _read_until(rx, suffix).decode("ascii").removesuffix("\r\n")
        if line == "?":
            assert reply.endswith(">") and "\n" not in reply, reply
        return reply

    assert exchange("$H") == "error:3"
    assert exchange("$I", b"ok\r\n") == f"[VER:Paw {VERSION}:]\r\nok"
    rejected = profile in {"invalid", "conflict", "invalid_limit"}
    label = TEST_LABEL if profile == "renamed" else BOARD_NAMES[board]
    if rejected:
        label = "unconfigured"
        assert exchange("$/interlock/arm_pin") == "error:152"
        assert exchange("$/stepping/idle_ms") == "error:152"
    else:
        ms = {"max_idle": MAX_IDLE_MS, "default_idle": 255}.get(
            profile, PROFILE_IDLE_MS
        )
        query = "$/stepping/idle_ms"
        assert exchange(query, b"ok\r\n") == f"{query}={ms}\r\nok"
    assert exchange("$/board", b"ok\r\n") == f"$/board={label}\r\nok"
    if board == PCW and not rejected:
        # No UART1 peer or external interlock in the ESP32 machine.
        pin = 33 if profile == "remapped" else 27
        query = "$/interlock/arm_pin"
        assert exchange(query, b"ok\r\n") == f"{query}=gpio.{pin}\r\nok"
        assert exchange("$GD", b"ok\r\n") == f"{pin} GPIO{pin} O0\r\nok"
    elif board == MKS and not rejected:
        query = "$/interlock/arm_pin"
        assert exchange(query, b"ok\r\n") == f"{query}=NO_PIN\r\nok"
        assert exchange("$GD") == "error:3"
    if board == PCW or rejected or profile == "missing_i2s":
        assert exchange("?").startswith("<ConfigAlarm|")
        assert exchange("G2 X1") == "error:9"
        assert exchange("G1 X") == "error:9"
        assert exchange("$X") == "error:152"
        assert exchange("$MD") == "error:152"
        assert exchange("?").startswith("<ConfigAlarm|")
        assert exchange("M3 S750") == "error:9"
        assert exchange("G0X1Y1") == "error:9"
        assert "|FS:0,0" in exchange("?")
        return

    if profile == "coil_limits":
        for duty in (751, 750):
            assert exchange(f"M3S{duty}") == "ok"
            assert exchange("G4P1") == "ALARM:3"
            assert "|FS:0,0" in exchange("?")
            assert exchange("$X") == "ok"
            assert exchange("G4P0.01") == "ok"
        return

    assert exchange("G2 X1") == "error:20"
    assert exchange("G1 X") == "error:2"
    assert exchange("M3 S1001") == "error:38"
    assert exchange("G4 P2147484") == "error:39"
    assert exchange("?") == (
        "<Idle|MPos:0.000,0.000,0.000|FS:0,0|WCO:0.000,0.000,0.000>"
    )
    for line in (
        "$10=0",
        "G92X0Y0Z0",
        "G91G1F1000",
        "X0.5",
        "Y0.5",
        "X0.5 Y-0.25",
        "G4P0",
        "M3S150",
        "G4P0.01",
    ):
        assert exchange(line) == "ok"
    assert exchange("?") == (
        "<Idle|WPos:1.000,0.250,0.000|FS:0,150|Ov:100,100,100|A:S>"
    )
    assert exchange("M5") == "ok"
    assert exchange("?") == ("<Idle|WPos:1.000,0.250,0.000|FS:0,0|Ov:100,100,100>")
    assert exchange("$MD", b"ok\r\n") == "[MSG:INFO: Disabling all motors]\r\nok"
    assert exchange("X20F60") == "ok"
    # Sample the cruise portion of the 20-second move.
    time.sleep(0.1)
    running = exchange("?")
    rate = 60 if profile == "cartesian" else 85
    assert running.startswith("<Run|")
    assert f"FS:{rate},0" in running.rstrip(">").split("|")
    assert exchange("$MD") == "error:8"
    # Deliver the reset and stale commands together in the RX FIFO.
    # They must not unlock the interrupted move or energize PWM.
    tx.write(b"\x18$X\nM3S1000\n")
    _read_until(rx, BANNER)
    after_reset = exchange("?")
    assert after_reset.startswith("<Alarm|") and "|FS:0,0" in after_reset
    assert exchange("$X") == "ok"
    assert exchange("?").startswith("<Idle|")

    assert exchange("M3S150") == "ok"
    assert exchange("G91G1X20F60") == "ok"
    # The unlock queued behind the stop must not re-arm the coil.
    tx.write(b"!$X\nM3S750\n")
    assert _read_until(rx, b"\r\n") == b"ALARM:3\r\n"
    assert exchange("~") == "error:20"
    stopped = exchange("?")
    assert stopped.startswith("<Alarm|") and "|FS:0,0" in stopped
    assert exchange("$X") == "ok"
    assert exchange("?").startswith("<Idle|")
