"""Send GRBL commands and read their replies over one serial port.

The wire lock keeps each command and its acknowledgement together, even
when status queries and shutdown requests arrive from different threads.
"""

import logging
import re
import threading
import time
from typing import TYPE_CHECKING

from physiclaw.core.hardware.device import (
    DeviceAlarm,
    DeviceTimeout,
    ProtocolError,
)

if TYPE_CHECKING:
    from physiclaw.core.hardware.grbl import SerialPort

log = logging.getLogger(__name__)


def is_error_reply(line: str) -> bool:
    """Match one complete numeric GRBL error."""
    return re.fullmatch(r"error: *[0-9]+", line) is not None


def is_status_report(line: str) -> bool:
    """A single complete report. Joined or truncated reports have no valid state."""
    return re.fullmatch(r"<[^<>]+>", line) is not None


def machine_state(status: str) -> str:
    """Read just the state from a complete status report, or '' on timeout."""
    return status[1:-1].partition("|")[0] if is_status_report(status) else ""


def is_idle(status: str) -> bool:
    """Poll busy states, but fail immediately on a controller alarm."""
    state = machine_state(status)
    if state in {"Alarm", "ConfigAlarm", "Critical"}:
        raise DeviceAlarm(f"GRBL alarm while waiting for idle: {status}")
    return state == "Idle"


def _decode_reply(raw: bytes) -> str:
    try:
        return raw.decode("utf-8").strip()
    except UnicodeError as exc:
        raise ProtocolError("Invalid UTF-8 in GRBL reply; reconnect") from exc


def check_unsolicited_reply(line: str) -> None:
    """Reject faults or unmatched replies during a command or status read."""
    if line.startswith("<"):
        is_idle(line)  # A realtime alarm also invalidates any move in progress.
        return
    if line.startswith(("rst:0x", "Grbl ", "[MSG:RST]")):
        raise ProtocolError(f"GRBL reset: {line}; reconnect")
    if line == "ok":
        raise ProtocolError("Unexpected GRBL acknowledgment; reconnect")
    if line.startswith(("error", "ALARM")):
        if re.fullmatch(r"ALARM: *[0-9]+", line):
            raise DeviceAlarm(f"GRBL alarm: {line}; reconnect before unlocking")
        if is_error_reply(line):
            raise ProtocolError(f"Unexpected GRBL error: {line}; reconnect")
        raise ProtocolError(f"Malformed GRBL reply: {line}; reconnect")


class SerialTransport:
    """One GRBL wire: an open ``serial.Serial`` plus the line protocol."""

    # Four of the arm's 3s serial timeouts. Diagnostic chatter must not
    # keep the acknowledgment loop alive forever. Each native read also
    # has the port's own timeout and a size bound.
    RESPONSE_TIMEOUT_SECONDS = 12.0
    MAX_REPLY_BYTES = 4096

    def __init__(self, ser: "SerialPort") -> None:
        self.ser = ser
        # RLock, not Lock: cheap insurance if a caller ever nests a send
        # inside a send-driven callback; never a behavioral difference on
        # the current straight-line call paths.
        self._lock = threading.RLock()
        self._buffer = bytearray()
        self._synchronized = True

    def query(self, cmd: str) -> list[str]:
        """Collect a bounded multiline response through its final acknowledgment."""
        lines: list[str] = []
        self._exchange(cmd, lines=lines)
        return lines

    def send(self, cmd: str, wait_ok: bool = True) -> None:
        """Send a single command and wait for its acknowledgment by default.

        A timeout, framing failure, or wait_ok=False leaves acknowledgment
        ownership unknown: reconnect before sending another command. M5
        remains available as an unacknowledged emergency release.
        """
        self._exchange(cmd, wait_ok=wait_ok)

    def _exchange(
        self,
        cmd: str,
        *,
        wait_ok: bool = True,
        lines: list[str] | None = None,
    ) -> None:
        if (
            not isinstance(cmd, str)
            or not cmd.strip()
            or not cmd.isascii()
            or not cmd.isprintable()
            or any(char in cmd for char in "?!~")
        ):
            raise ValueError(
                "GRBL command must be one ASCII line without realtime controls"
            )
        with self._lock:
            try:
                if not self._synchronized:
                    raise ProtocolError(
                        "GRBL reply stream is unsynchronized; reconnect"
                    )
                self._synchronized = False
                self._drain_pending()
            except Exception:
                # A failed preflight must never prevent an emergency coil release.
                if cmd == "M5":
                    self.ser.write(b"M5\n")
                raise
            log.debug(f"[GRBL] sent {cmd}")
            # One LF per command avoids extra acknowledgments for empty lines.
            request = (cmd + "\n").encode()
            self.ser.write(request)

            if not wait_ok:
                return

            reply = self._read_reply(cmd, lines)
            # A stop mid-line makes Paw reject everything through the next LF.
            # Only retry a read-only identity query after a bare error:1.
            if cmd == "$I" and lines == [] and reply == "error:1":
                self.ser.write(request)
                reply = self._read_reply(cmd, lines)
            self._synchronized = True
            if reply != "ok":
                raise ProtocolError(f"GRBL error: {reply}  command: {cmd}")

    def _read_reply(self, cmd: str, lines: list[str] | None) -> str:
        """Read through the acknowledgment and check for queued faults before returning."""
        deadline = time.monotonic() + self.RESPONSE_TIMEOUT_SECONDS
        empty_reads = 0
        reply_bytes = 0
        while time.monotonic() < deadline:
            raw = self._read_line(deadline)
            if raw is None:
                empty_reads += 1
                if empty_reads > 3:
                    break
                continue
            empty_reads = 0
            line = _decode_reply(raw)
            log.debug(f"[GRBL] got {line}")
            if line == "ok" or is_error_reply(line):
                self._drain_pending()
                return line
            check_unsolicited_reply(line)
            if lines is not None:
                reply_bytes += len(raw)
                if reply_bytes > self.MAX_REPLY_BYTES:
                    raise ProtocolError(
                        f"GRBL query reply exceeds {self.MAX_REPLY_BYTES} bytes"
                    )
                lines.append(line)
        raise DeviceTimeout(f"GRBL not responding, command: {cmd}")

    def _drain_pending(self, status: str = "") -> str:
        """Reject queued faults and keep only reports from the current status query."""
        if not self._buffer and not self.ser.in_waiting:
            return status
        deadline = time.monotonic() + 0.1
        total = 0
        while self._buffer or self.ser.in_waiting:
            raw = self._read_line(deadline)
            if raw is None:
                raise ProtocolError("Incomplete pending GRBL reply; reconnect")
            total += len(raw)
            if total > self.MAX_REPLY_BYTES:
                raise ProtocolError("Excess pending GRBL data; reconnect")
            line = _decode_reply(raw)
            check_unsolicited_reply(line)
            if status and is_status_report(line):
                status = line
        return status

    def _read_line(self, deadline: float) -> bytes | None:
        """Read a complete line under the wire lock, retaining partial bytes.

        Read available chunks, limiting each native read to the remaining
        time. Unlike read_until(), this also bounds the last blocking read.
        None means this read timed out; a caller may retry within its budget.
        """
        while time.monotonic() < deadline:
            end = self._buffer.find(b"\n")
            if end >= 0:
                line = bytes(self._buffer[: end + 1])
                del self._buffer[: end + 1]
                return line
            if len(self._buffer) >= self.MAX_REPLY_BYTES:
                self._synchronized = False
                raise ProtocolError(f"GRBL reply exceeds {self.MAX_REPLY_BYTES} bytes")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            timeout = self.ser.timeout
            read_timeout = remaining if timeout is None else min(timeout, remaining)
            try:
                if read_timeout != timeout:
                    self.ser.timeout = read_timeout
                chunk = self.ser.read(
                    min(
                        self.ser.in_waiting or 1,
                        self.MAX_REPLY_BYTES - len(self._buffer),
                    )
                )
            finally:
                if read_timeout != timeout:
                    self.ser.timeout = timeout
            self._buffer.extend(chunk)
            if not chunk:
                return None
        return None

    def query_status(self, *, startup: bool = False) -> str:
        """Query current status (`?`), return a complete `<...>` line or ''."""
        with self._lock:
            try:
                self._drain_pending()
                self.ser.write(b"?")
                return self._read_status(startup=startup)
            except Exception:
                self._synchronized = False
                raise

    def _read_status(self, *, startup: bool) -> str:
        time.sleep(0.1)
        deadline = time.monotonic() + (
            self.ser.timeout or self.RESPONSE_TIMEOUT_SECONDS
        )
        while (raw := self._read_line(deadline)) is not None:
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeError:
                continue  # Corrupted coordinates must not become plausible numbers.
            if is_status_report(line):
                # Only the startup policy may handle an initial alarm itself.
                if not startup:
                    check_unsolicited_reply(line)
                line = self._drain_pending(line)
                log.debug(f"[GRBL] got {line}")
                return line
            check_unsolicited_reply(line)
        return ""

    def read_startup(self, max_bytes: int = 256) -> str:
        """Drain the available boot banner without waiting on a quiet port.

        The former blocking-read fallback size, max_bytes, is kept for callers.
        """
        with self._lock:
            available = self.ser.in_waiting
            if not available:
                return ""
            return self.ser.read(available).decode("utf-8", errors="ignore")

    def reset_input_buffer(self) -> None:
        with self._lock:
            self.ser.reset_input_buffer()
            self._buffer.clear()

    def send_bounded(self, cmd: str, *, lock_timeout: float) -> bool:
        """Send a command if the wire lock becomes available within ``lock_timeout`` seconds.

        Return False if the wait expires. Once the lock is acquired, normal send
        timeouts and errors apply.
        """
        if not self._lock.acquire(timeout=lock_timeout):
            log.warning(
                "[GRBL] wire lock held > %.1fs — skipping %r", lock_timeout, cmd
            )
            return False
        try:
            self.send(cmd)
            return True
        finally:
            self._lock.release()

    def close(self) -> None:
        self.ser.close()
        log.debug("[GRBL] serial port closed")
