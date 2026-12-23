"""Identify Paw over GRBL and check that the arm is ready for use."""

import errno
import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Protocol

import serial
import serial.tools.list_ports
from serial.tools.list_ports_common import ListPortInfo

from physiclaw.common.firmware import BOARD_NAMES, MKS, PCW, USB_BOARDS, is_paw_version
from physiclaw.common.logger.evidence import record_event
from physiclaw.core.hardware.device import (
    DeviceAlarm,
    DeviceNotFound,
    DeviceTimeout,
    HardwareError,
    ProtocolError,
)
from physiclaw.core.hardware.solenoid import Solenoid
from physiclaw.core.hardware.transport import SerialTransport, machine_state

log = logging.getLogger(__name__)

GRBL_BAUDRATE = 115200
GCODE_UNLOCK = "$X"
GCODE_VERSION = "$I"
_MKS_PROFILE = BOARD_NAMES[MKS].upper()
_PCW_PROFILE = BOARD_NAMES[PCW].upper()
type _Query = Callable[[str], list[str]]


class FirmwareMismatch(DeviceNotFound):
    """The connected controller needs a compatible Paw firmware and profile."""


class BoardProfileMismatch(FirmwareMismatch):
    """Paw is installed, but the reported profile conflicts with the USB bridge."""


# Skip ports that are never GRBL devices
_SKIP_KEYWORDS = {"bluetooth", "bt-", "debug", "wlan", "wifi", "airpods"}

# GRBL boards typically use CH340/CP210x/FTDI USB-serial chips. Match on
# both macOS-style device names (`/dev/tty.usbserial-XXXX`) and Windows-style
# port descriptions (`USB-SERIAL CH340 (COM3)`, `Arduino Uno (COM5)`).
_LIKELY_KEYWORDS = {
    "ch340",
    "cp210",
    "ftdi",
    "usbserial",
    "usbmodem",
    "wch",
    "serial",
    "arduino",
    "prolific",
}

# Also probe common USB-serial adapters that do not identify a specific board.
_LIKELY_VIDS = {vid for vid, _ in USB_BOARDS} | {
    0x0403,  # FTDI
    0x067B,  # Prolific PL2303
    0x303A,  # Espressif native USB
}


class SerialPort(Protocol):
    timeout: float | None

    @property
    def in_waiting(self) -> int: ...

    def read(self, size: int, /) -> bytes: ...
    def write(self, data: bytes, /) -> int | None: ...
    def reset_input_buffer(self) -> None: ...
    def close(self) -> None: ...


class SerialBackend(Protocol):
    def list_ports(self) -> Sequence[ListPortInfo]: ...

    def open(
        self,
        port: str,
        baudrate: int,
        *,
        timeout: float,
        write_timeout: float | None = None,
    ) -> SerialPort: ...


class NativeSerialBackend:
    def list_ports(self) -> Sequence[ListPortInfo]:
        return serial.tools.list_ports.comports()

    def open(
        self,
        port: str,
        baudrate: int,
        *,
        timeout: float,
        write_timeout: float | None = None,
    ) -> SerialPort:
        return serial.Serial(
            port, baudrate, timeout=timeout, write_timeout=write_timeout
        )


NATIVE_SERIAL = NativeSerialBackend()


def _port_key(port: str) -> str:
    # COM12 and \\.\COM12 name the same serial device.
    if match := re.fullmatch(r"(?:\\\\[.?]\\)?(COM[0-9]+)", port, re.IGNORECASE):
        return match[1].upper()
    # Resolve Linux by-id links and macOS tty/callout aliases.
    path = os.path.normcase(os.path.realpath(port))
    if path.startswith("/dev/tty."):
        return "/dev/cu." + path.removeprefix("/dev/tty.")
    return path


@dataclass(frozen=True)
class USBPort:
    """Snapshot the USB bridge when selecting a serial device."""

    device: str
    vid: int | None
    pid: int | None
    serial_number: str | None

    @property
    def board(self) -> str | None:
        if self.vid is None or self.pid is None:
            return None
        return USB_BOARDS.get((self.vid, self.pid))


def usb_port_info(
    port: str | ListPortInfo, *, backend: SerialBackend = NATIVE_SERIAL
) -> USBPort:
    """Keep the USB metadata from discovery. Only explicit paths need a lookup."""
    if isinstance(port, str):
        key = _port_key(port)
        device = key if key.startswith("COM") else port
        entry = next(
            (p for p in backend.list_ports() if _port_key(p.device) == key), None
        )
    else:
        device, entry = port.device, port
    return USBPort(
        device,
        getattr(entry, "vid", None),
        getattr(entry, "pid", None),
        getattr(entry, "serial_number", None),
    )


def _probe_port(
    port: str, baudrate: int = GRBL_BAUDRATE, *, backend: SerialBackend = NATIVE_SERIAL
) -> str:
    """Probe identity only. A matching USB bridge never proves Paw is installed."""
    with closing(backend.open(port, baudrate, timeout=2, write_timeout=2)) as ser:
        time.sleep(2)
        ser.reset_input_buffer()
        probe = SerialTransport(ser)
        probe.RESPONSE_TIMEOUT_SECONDS = 2
        lines = probe.query(GCODE_VERSION)
    record_event(
        "arm.serial_probe_reply",
        port=port,
        baudrate=baudrate,
        reply="\n".join(lines),
    )
    return _firmware_version(lines, probe_port=port)


def candidate_port_infos(
    *, backend: SerialBackend = NATIVE_SERIAL
) -> list[ListPortInfo]:
    """List USB ports by device name, with likely serial adapters first."""
    likely = []
    other = []
    for port in sorted(backend.list_ports(), key=lambda p: p.device):
        vid = getattr(port, "vid", None)
        if vid is None:  # Built-in and virtual UARTs have no USB vendor ID.
            continue
        name = f"{port.device} {port.description or ''}".lower()
        if any(kw in name for kw in _SKIP_KEYWORDS):
            continue
        if vid in _LIKELY_VIDS or any(kw in name for kw in _LIKELY_KEYWORDS):
            likely.append(port)
        else:
            other.append(port)
    return likely + other


def candidate_ports(*, backend: SerialBackend = NATIVE_SERIAL) -> list[str]:
    """Device names that detect_grbl() would probe. For diagnostics."""
    return [p.device for p in candidate_port_infos(backend=backend)]


def _adapter_key(port: ListPortInfo) -> tuple[int, int, str] | None:
    """Follow a known USB adapter if it reappears with a different port name."""
    vid, pid = port.vid, getattr(port, "pid", None)
    if vid is None or pid is None or (vid, pid) not in USB_BOARDS:
        return None
    return vid, pid, getattr(port, "serial_number", None) or port.device


def detect_grbl(
    *, backend: SerialBackend = NATIVE_SERIAL, raise_on_unsupported: bool = False
) -> str | None:
    """Return the first Paw controller's device name, or None."""
    port = detect_grbl_port(backend=backend, raise_on_unsupported=raise_on_unsupported)
    return port.device if port else None


def detect_grbl_port(
    *, backend: SerialBackend = NATIVE_SERIAL, raise_on_unsupported: bool = False
) -> USBPort | None:
    """Return the successful probe's port, including its USB bridge identity."""
    ports = candidate_port_infos(backend=backend)
    record_event(
        "arm.serial_candidates",
        ports=[
            {
                "device": p.device,
                "description": p.description,
                "vid": p.vid,
                "pid": getattr(p, "pid", None),
            }
            for p in ports
        ],
    )
    if not ports:
        log.warning(
            "[GRBL] no candidate serial ports found",
            extra={"console_message": "Arm not found — check its USB cable and power"},
        )
        return None

    log.debug(f"[GRBL] scanning {len(ports)} serial port(s)")
    mismatch = None
    retry: set[tuple[int, int, str]] = set()
    for attempt in range(2):
        for port in ports:
            try:
                version = _probe_port(port.device, backend=backend)
            except (OSError, HardwareError) as exc:
                record_event(
                    "arm.serial_probe_failed",
                    port=port.device,
                    baudrate=GRBL_BAUDRATE,
                    exception_type=type(exc).__name__,
                    message=str(exc),
                )
                if isinstance(exc, FirmwareMismatch):
                    mismatch = exc
                missing = isinstance(exc, DeviceTimeout) or (
                    isinstance(exc, OSError)
                    and exc.errno in {errno.ENOENT, errno.ENODEV}
                )
                if missing and (key := _adapter_key(port)) is not None:
                    retry.add(key)
                continue
            log.debug("[GRBL] Found controller on %s [%s]", port.device, version)
            return usb_port_info(port)
        if attempt or not retry:
            break
        # A board may still be booting or re-enumerating. Retry only
        # missing adapters, on fresh connections, after all other ports.
        time.sleep(0.25)
        ports = [
            p for p in candidate_port_infos(backend=backend) if _adapter_key(p) in retry
        ]
    if mismatch and raise_on_unsupported:
        raise mismatch
    return None


def _firmware_version(lines: Sequence[str], *, probe_port: str | None = None) -> str:
    """Accept only a standalone Paw identity. Ambiguous replies never prompt a flash."""
    identities = [line for line in lines if line.startswith("[VER:")]
    identity = identities[0] if len(identities) == 1 else ""
    match = re.fullmatch(r"\[VER:([^\[\]:]+):([^\[\]]*)\]", identity)
    if match:
        version, extra = match.groups()
        supported = is_paw_version(version)
        if supported and len(lines) == 1 and not extra:
            return version
        if not supported and probe_port is not None:
            raise FirmwareMismatch(
                f"The controller on {probe_port} reported unsupported firmware. "
                "Install Paw firmware for this board and reconnect."
            )
    raise ProtocolError("Unsupported firmware version in $I. Paw firmware required.")


def _read_setting(query: _Query, path: str) -> str:
    """Read one named setting from the active controller profile."""
    cmd = f"$/{path}"
    lines = query(cmd)
    if len(lines) != 1 or not lines[0].startswith(f"{cmd}="):
        raise ProtocolError(f"Missing or ambiguous controller setting {cmd}")
    value = lines[0].partition("=")[2]
    if not value:
        raise ProtocolError(f"Empty controller setting {cmd}")
    return value


def _check_pcw_interlock(query: _Query) -> None:
    """Verify the physical gate even when the controller reports Idle."""
    if _read_setting(query, "interlock/arm_pin") != "gpio.27":
        raise ProtocolError("Unexpected PCW-MC-01 actuator gate configuration")
    gate = query("$GD")
    if gate == ["27 GPIO27 O0"]:
        raise DeviceAlarm(
            "PCW-MC-01 actuator gate is disabled (GPIO27 low). "
            "Check the rig and restore the parked position before restarting the board."
        )
    if gate != ["27 GPIO27 O1"]:
        raise ProtocolError("Cannot verify PCW-MC-01 actuator gate on GPIO27")


def _idle_and_released(status: str) -> bool:
    """Require one unambiguous feed and PWM field in a complete Idle report."""
    fields = [
        field
        for field in status[1:-1].split("|")
        if field.lstrip().upper().startswith("FS")
    ]
    return machine_state(status) == "Idle" and fields == ["FS:0,0"]


def prepare_controller(
    query: _Query,
    query_status: Callable[[], str],
    *,
    expected_board: str | None = None,
) -> str:
    """Verify that Paw is idle and armed, then return its firmware identity."""
    firmware = _firmware_version(query(GCODE_VERSION))
    label = _read_setting(query, "board")
    board = label.upper()
    if expected_board is not None and board != BOARD_NAMES[expected_board].upper():
        raise BoardProfileMismatch(
            f"Paw reports {label}. The USB bridge matches {BOARD_NAMES[expected_board]}. "
            "Check the port and board profile."
        )

    status = query_status()
    state = machine_state(status)
    # The editable board label cannot establish whether a gate is wired.
    if board == _MKS_PROFILE and state in {"Idle", "Alarm"}:
        if _read_setting(query, "interlock/arm_pin") != "NO_PIN":
            if state == "Alarm":
                raise DeviceAlarm(
                    "An interlocked controller requires an explicit unlock."
                )
            raise ProtocolError("Unexpected MKS-DLC32 actuator gate configuration")
        if state == "Alarm":
            log.debug("[GRBL] alarm detected, unlocking...")
            query(GCODE_UNLOCK)
            status = query_status()
    if not status:
        raise DeviceTimeout("No GRBL status during arm setup")
    if machine_state(status) != "Idle":
        raise DeviceAlarm(f"Cannot start unless GRBL is idle: {status}")
    if board == _PCW_PROFILE:
        _check_pcw_interlock(query)
    elif board != _MKS_PROFILE:
        raise ProtocolError(f"Unrecognized board profile: {board}. Check config.yaml.")

    # Idle describes motion. A missing PWM field cannot rule out a pressed tip.
    if not _idle_and_released(status):
        query(Solenoid.GCODE_OFF)
        if not _idle_and_released(query_status()):
            raise DeviceAlarm("Cannot confirm solenoid release during arm setup.")
    return firmware
