"""Bounded line/reply handling shared by the standalone GRBL diagnostics."""

import logging
import math
import time

from physiclaw.common.log_style import report_error

try:
    import serial
except ImportError:
    report_error(
        "pyserial not installed; install pyserial to run this diagnostic.",
        tag="diagnostic",
    )
    raise SystemExit(1) from None

from physiclaw.core.hardware import grbl
from physiclaw.core.hardware.transport import (
    SerialTransport,
    check_unsolicited_reply,
    is_error_reply,
    is_status_report,
)
from physiclaw.core.hardware.transport import is_idle as is_idle

RESPONSE_TIMEOUT_SECONDS = SerialTransport.RESPONSE_TIMEOUT_SECONDS
MAX_REPLY_BYTES = SerialTransport.MAX_REPLY_BYTES


def connect(port: str | None, log: logging.Logger) -> serial.Serial:
    """Open a Paw controller and verify its profile and interlock before use."""
    if port is None:
        log.info("Scanning serial ports for a Paw controller")
        try:
            selected = grbl.detect_grbl_port(raise_on_unsupported=True)
        except grbl.FirmwareMismatch as error:
            raise SystemExit(str(error)) from error
        if selected is None:
            raise SystemExit("No Paw controller responded. Pass --port explicitly.")
    else:
        selected = grbl.usb_port_info(port)
    port = selected.device
    log.info("Opening %s at %d baud", port, grbl.GRBL_BAUDRATE)
    ser = serial.Serial(port, grbl.GRBL_BAUDRATE, timeout=3, write_timeout=3)
    try:
        time.sleep(2)  # wait for board reset (DTR pulse on open)
        if available := ser.in_waiting:
            banner = ser.read(min(available, MAX_REPLY_BYTES))
            log.debug("Reset banner: %r", banner.decode("utf-8", "ignore").strip())
        ser.reset_input_buffer()
        wire = SerialTransport(ser)
        grbl.prepare_controller(
            wire.query,
            lambda: wire.query_status(startup=True),
            expected_board=selected.board,
        )
    except BaseException:
        ser.close()
        raise
    return ser


def read_line(ser: serial.Serial, deadline: float) -> str | None:
    """Read one complete line with bounded bytes and native read timeouts."""
    buffer = bytearray()
    saved_timeout = ser.timeout
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            timeout = (
                remaining if saved_timeout is None else min(saved_timeout, remaining)
            )
            if ser.timeout != timeout:
                ser.timeout = timeout
            chunk = ser.read(1)
            if time.monotonic() >= deadline:
                return None
            if not chunk:
                continue
            buffer.extend(chunk)
            if chunk == b"\n":
                return buffer.decode("utf-8").strip()
            if len(buffer) >= MAX_REPLY_BYTES:
                raise RuntimeError(f"GRBL reply exceeds {MAX_REPLY_BYTES} bytes")
        return None
    finally:
        if ser.timeout != saved_timeout:
            ser.timeout = saved_timeout


def _pending(ser: serial.Serial, status: str = "") -> str:
    """Consume queued diagnostics and reject faults before another command."""
    if not ser.in_waiting:
        return status
    deadline = time.monotonic() + 0.1
    total = 0
    while ser.in_waiting:
        line = read_line(ser, deadline)
        if line is None:
            raise RuntimeError("Incomplete pending GRBL reply; reconnect")
        total += len(line.encode()) + 1
        if total > MAX_REPLY_BYTES:
            raise RuntimeError("Excess pending GRBL data; reconnect")
        check_unsolicited_reply(line)
        if status and is_status_report(line):
            status = line
    return status


def send(
    ser: serial.Serial,
    cmd: str,
    *,
    log: logging.Logger,
    timeout: float = RESPONSE_TIMEOUT_SECONDS,
) -> None:
    """Send one line, block until 'ok'. Raise on error/alarm."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("response timeout must be finite and positive")
    try:
        _pending(ser)
    except Exception:
        if cmd == "M5":
            ser.write(b"M5\n")
        raise
    log.debug("TX %s", cmd)
    # Match the arm transport's single LF terminator.
    ser.write((cmd + "\n").encode())
    deadline = time.monotonic() + timeout
    while (line := read_line(ser, deadline)) is not None:
        log.debug("RX %s", line)
        if line == "ok":
            _pending(ser)
            return
        if is_error_reply(line):
            raise RuntimeError(f"GRBL error on {cmd!r}: {line}")
        check_unsolicited_reply(line)
    raise RuntimeError(f"no reply to: {cmd}")


def query_status(
    ser: serial.Serial, *, timeout: float = 3.0, startup: bool = False
) -> str:
    """Send '?' and read a fresh status, checking any additional queued reports."""
    _pending(ser)
    ser.write(b"?")
    deadline = time.monotonic() + timeout
    while (line := read_line(ser, deadline)) is not None:
        if is_status_report(line):
            if not startup:
                check_unsolicited_reply(line)
            return _pending(ser, line)
        check_unsolicited_reply(line)
    return ""
