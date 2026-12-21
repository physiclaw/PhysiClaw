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
    is_status_report,
)
from physiclaw.core.hardware.transport import is_idle as is_idle

RESPONSE_TIMEOUT_SECONDS = SerialTransport.RESPONSE_TIMEOUT_SECONDS
MAX_REPLY_BYTES = SerialTransport.MAX_REPLY_BYTES


def connect(port: str | None, log: logging.Logger) -> serial.Serial:
    """Resolve the FluidNC port, open it, and drain the reset banner."""
    if port is None:
        log.info("Scanning serial ports for a FluidNC board")
        port = grbl.detect_grbl()
        if port is None:
            raise SystemExit("No FluidNC device found. Pass --port explicitly.")
    log.info("Opening %s at %d baud", port, grbl.GRBL_BAUDRATE)
    ser = serial.Serial(port, grbl.GRBL_BAUDRATE, timeout=3, write_timeout=3)
    try:
        time.sleep(2)  # wait for board reset (DTR pulse on open)
        if available := ser.in_waiting:
            banner = ser.read(min(available, MAX_REPLY_BYTES))
            log.debug("Reset banner: %r", banner.decode("utf-8", "ignore").strip())
        ser.reset_input_buffer()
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
    lines: list[str] | None = None,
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
    # LF gives one acknowledgment per command; FluidNC can acknowledge
    # CRLF twice, leaving a stale 'ok' for the next command.
    ser.write((cmd + "\n").encode())
    deadline = time.monotonic() + timeout
    reply_bytes = 0
    while (line := read_line(ser, deadline)) is not None:
        log.debug("RX %s", line)
        if line == "ok":
            _pending(ser)
            return
        if line.startswith("error"):
            raise RuntimeError(f"GRBL error on {cmd!r}: {line}")
        check_unsolicited_reply(line)
        if lines is not None:
            reply_bytes += len(line.encode()) + 1
            if reply_bytes > MAX_REPLY_BYTES:
                raise RuntimeError(f"GRBL query reply exceeds {MAX_REPLY_BYTES} bytes")
            lines.append(line)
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


def prepare_controller(ser: serial.Serial, log: logging.Logger) -> None:
    """Use the arm's startup checks with the diagnostic's bounded serial reads."""

    def query(cmd: str) -> list[str]:
        lines: list[str] = []
        send(ser, cmd, log=log, lines=lines)
        return lines

    grbl.prepare_controller(query, lambda: query_status(ser, startup=True))
