"""Detect FluidNC controllers and check that the arm is ready for use."""

import logging
import re
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from typing import Protocol

import serial
import serial.tools.list_ports
from serial.tools.list_ports_common import ListPortInfo

from physiclaw.common.logger.evidence import record_event
from physiclaw.core.hardware.device import (
    DeviceAlarm,
    DeviceTimeout,
    HardwareError,
    ProtocolError,
)
from physiclaw.core.hardware.transport import SerialTransport, machine_state

log = logging.getLogger(__name__)

GRBL_BAUDRATE = 115200
GCODE_UNLOCK = "$X"
GCODE_VERSION = "$I"
_MKS_PROFILE = "MKS-DLC32 V2.1"
_PCW_PROFILE = "PCW-MC-01 V1.0"
type _Query = Callable[[str], list[str]]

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

# USB vendor IDs help rank likely GRBL ports across operating systems.
_LIKELY_VIDS = frozenset(
    {
        0x1A86,  # QinHeng CH340/CH341 — MKS DLC32 V2.1
        0x10C4,  # Silicon Labs CP210x — PCW-MC-01
        0x0403,  # FTDI
        0x067B,  # Prolific PL2303
        0x303A,  # Espressif — native-USB ESP32-S2/S3/C3
    }
)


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


def _probe_port(
    port: str, baudrate: int = GRBL_BAUDRATE, *, backend: SerialBackend = NATIVE_SERIAL
) -> str | None:
    """Identify FluidNC with $I without resetting the controller."""
    try:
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
            return _fluidnc_version(lines)
    except (serial.SerialException, OSError, HardwareError) as exc:
        record_event(
            "arm.serial_probe_failed",
            port=port,
            baudrate=baudrate,
            exception_type=type(exc).__name__,
            message=str(exc),
        )
    return None


def _port_priority(port_info: ListPortInfo) -> int:
    """Lower value = probe first. Likely USB-serial chips first, unlikely ports last."""
    vid = getattr(port_info, "vid", None)
    # Built-in / virtual UARTs (Linux /dev/ttyS*, Pi /dev/ttyAMA*, motherboard
    # COM ports) report no USB vendor id and are never the GRBL board — a real
    # USB-serial adapter always has one. Skip them so we don't auto-pick a
    # phantom port like /dev/ttyS0 when the board isn't connected/powered.
    if vid is None:
        return 99
    name = (port_info.device + " " + (port_info.description or "")).lower()
    if any(kw in name for kw in _SKIP_KEYWORDS):
        return 99  # bluetooth / wifi / debug — skip
    # A known USB-serial VID, or a chip keyword in the name, → most likely GRBL.
    # VID is checked first because it's the same across all OSes; the keyword
    # fallback catches clone chips with an unlisted VID.
    if vid in _LIKELY_VIDS or any(kw in name for kw in _LIKELY_KEYWORDS):
        return 0
    return 50  # some other USB device — probe after likely ones


def candidate_port_infos(
    *, backend: SerialBackend = NATIVE_SERIAL
) -> list[ListPortInfo]:
    """List candidate serial ports in probe order without opening them."""
    return sorted(
        [p for p in backend.list_ports() if _port_priority(p) < 99],
        key=lambda p: (_port_priority(p), p.device),
    )


def candidate_ports(*, backend: SerialBackend = NATIVE_SERIAL) -> list[str]:
    """Device names that detect_grbl() would probe. For diagnostics."""
    return [p.device for p in candidate_port_infos(backend=backend)]


def detect_grbl(*, backend: SerialBackend = NATIVE_SERIAL) -> str | None:
    """Scan serial ports and return the first FluidNC device port, or None.

    Skips Bluetooth/debug ports and probes likely USB-serial ports first.
    """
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
    for port_info in ports:
        desc = port_info.description or ""
        log.debug(f"[GRBL] trying {port_info.device} ({desc})")

        version = _probe_port(port_info.device, backend=backend)
        if version:
            log.debug("FluidNC found on %s [%s]", port_info.device, version)
            return port_info.device
        log.debug("[GRBL] No FluidNC response on %s", port_info.device)

    return None


def _fluidnc_version(lines: Sequence[str]) -> str:
    """Require a single FluidNC version in the $I reply."""
    # [VER:firmware:user build info]. Ignore the user-supplied suffix.
    versions = [line for line in lines if line.startswith("[VER:")]
    if len(versions) != 1:
        raise ProtocolError("Missing or ambiguous GRBL firmware version in $I")
    match = re.fullmatch(r"\[VER:([^:\[\]]+)(?::[^\[\]]*)?\]", versions[0])
    if not match:
        raise ProtocolError("Malformed GRBL firmware version in $I")
    version = match[1].strip()
    if "fluidnc" not in version.lower().split():
        raise ProtocolError(
            f"Unsupported firmware version: {version}. FluidNC required."
        )
    return version


def _fluidnc_setting(query: _Query, path: str) -> str:
    """Read one named setting without changing the active FluidNC profile."""
    cmd = f"$/{path}"
    values = [
        line.partition("=")[2].strip()
        for line in query(cmd)
        if line.startswith(f"{cmd}=")
    ]
    if len(values) != 1 or not values[0]:
        raise ProtocolError(f"Missing or ambiguous FluidNC setting {cmd}")
    return values[0]


def _check_pcw_interlock(query: _Query) -> None:
    """A disarmed PCW still acknowledges moves and advances its reported position."""
    if _fluidnc_setting(query, "user_outputs/digital0_pin") != "gpio.27":
        raise ProtocolError("Unexpected PCW-MC-01 actuator gate configuration")
    pins = (line.split() for line in query("$GD"))
    gate = [fields for fields in pins if fields and fields[0] == "27"]
    if gate == [["27", "GPIO27", "O0"]]:
        raise DeviceAlarm(
            "PCW-MC-01 actuator gate is disabled (GPIO27 low). "
            "Check the rig and restore the parked position before restarting the board."
        )
    if gate != [["27", "GPIO27", "O1"]]:
        raise ProtocolError("Cannot verify PCW-MC-01 actuator gate on GPIO27")


def prepare_controller(query: _Query, query_status: Callable[[], str]) -> None:
    """Verify that a supported FluidNC controller is idle and armed."""
    _fluidnc_version(query(GCODE_VERSION))
    board = _fluidnc_setting(query, "board").upper()

    status = query_status()
    # On PCW, $X runs an after_unlock macro that enables both actuators.
    if board == _MKS_PROFILE and machine_state(status) == "Alarm":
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
        raise ProtocolError(f"Unrecognized FluidNC board: {board}. Check config.yaml.")
