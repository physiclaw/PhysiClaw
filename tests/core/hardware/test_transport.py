"""Tests for `physiclaw.core.hardware.transport` — SerialTransport.

The public transport API is exercised with fragmented serial replies, bounded
clocks and I/O faults. Assertions protect acknowledgment ownership, motion
refusal, emergency release, framing and lock behavior. `test_arm.py` also
exercises the protocol through physical gesture commands.
"""

from __future__ import annotations

import time
from collections import deque
from itertools import count, pairwise
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from physiclaw.core.hardware import transport as transport_mod
from physiclaw.core.hardware.device import (
    DeviceAlarm,
    DeviceNotFound,
    DeviceTimeout,
    HardwareError,
    ProtocolError,
)
from physiclaw.core.hardware.transport import SerialTransport


class _FakeSerial:
    def __init__(self, responses=()):
        self.writes: list[bytes] = []
        self.responses = deque(responses)
        # Scripted replies become available only once a command is written.
        self.pending = bytearray()
        self.reply = bytearray()
        self.reading = False
        self.timeout: float | None = 3.0
        self.closed = False

    @property
    def in_waiting(self):
        if self.pending:
            return len(self.pending)
        return len(self.responses[0]) if self.reading and self.responses else 0

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        self.reading = True
        self.reply.clear()
        return len(data)

    def read(self, n: int) -> bytes:
        if self.pending:
            out = bytes(self.pending[:n])
            del self.pending[:n]
            return out
        chunk = self.responses.popleft() if self.responses else b""
        if len(chunk) > n:
            self.responses.appendleft(chunk[n:])
        part = chunk[:n]
        self.reply.extend(part)
        if b"\n" in part:
            self.reading = not any(
                line.strip() == b"ok" or line.startswith((b"error:", b"<"))
                for line in self.reply.split(b"\n")[:-1]
            )
        return part

    def reset_input_buffer(self) -> None:
        self.responses.clear()
        self.pending.clear()
        self.reading = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    "command",
    [
        "",
        " ",
        "G0 X1\nG0 X2",
        "G0 X1\r",
        "G0\x00",
        "G0\x18",
        "G0?",
        "G0!",
        "G0~",
        "G0\x7f",
        "G0 é",
        None,
    ],
)
def test_invalid_command_never_writes_or_poison_acknowledgments(command):
    serial = _FakeSerial([b"ok\n"])
    transport = SerialTransport(serial)

    with pytest.raises(ValueError, match="one ASCII line"):
        transport.send(command)
    assert serial.writes == []

    transport.send("G90")
    assert serial.writes == [b"G90\n"]


def test_send_raises_typed_timeout() -> None:
    t = SerialTransport(_FakeSerial(responses=[b""] * 10))

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        t.send("G0 X0 Y0")


def test_send_raises_typed_protocol_error() -> None:
    t = SerialTransport(_FakeSerial(responses=[b"error:23\n"]))

    with pytest.raises(ProtocolError, match="GRBL error"):
        t.send("G0 X0 Y0")


def test_send_raises_typed_alarm() -> None:
    t = SerialTransport(_FakeSerial(responses=[b"ALARM:1\n"]))

    with pytest.raises(DeviceAlarm, match="GRBL alarm"):
        t.send("G0 X0 Y0")


def test_regression_unsolicited_alarm_cannot_shift_later_acknowledgments() -> None:
    ser = _FakeSerial([b"ALARM:1\nerror:9\nok\nerror:23\n"])
    transport = SerialTransport(ser)

    with pytest.raises(DeviceAlarm, match="reconnect before unlocking"):
        transport.send("G0 X1")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("$X")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X2")

    assert ser.writes == [b"G0 X1\n"]


def test_regression_diagnostics_cannot_extend_ack_deadline(mocker) -> None:
    ser = _FakeSerial([b"[MSG:waiting]\n"] * 10 + [b"ok\n"])
    clock = SimpleNamespace(now=0.0)
    mocker.patch.object(time, "monotonic", side_effect=lambda: clock.now)
    read_bytes = ser.read

    def timed_read(n):
        clock.now += 1.0
        return read_bytes(n)

    read = mocker.patch.object(ser, "read", side_effect=timed_read)
    transport = SerialTransport(ser)
    mocker.patch.object(transport, "RESPONSE_TIMEOUT_SECONDS", 3.0)

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G4 P0.1")

    assert read.call_count == 3


def test_regression_split_ack_is_reassembled() -> None:
    ser = _FakeSerial([b"o", b"k\n"])
    transport = SerialTransport(ser)

    transport.send("G90")

    assert ser.writes == [b"G90\n"]


@pytest.mark.parametrize(
    ("command", "reply", "writes"),
    [
        ("$I", b"error:1\n", 2),
        ("$I", b"error:11\n", 1),
        ("$I", b"[VER:Paw 1.0.0:]\nerror:1\n", 1),
        ("$X", b"error:1\n", 1),
        ("M3 S500", b"error:1\n", 1),
        ("G0 X1", b"error:1\n", 1),
    ],
)
def test_only_a_bare_identity_line_error_gets_one_retry(command, reply, writes):
    ser = _FakeSerial([reply, b"error:1\n"])
    with pytest.raises(ProtocolError, match="GRBL error"):
        SerialTransport(ser).query(command)
    assert ser.writes == [(command + "\n").encode()] * writes


def test_pending_alarm_prevents_identity_retry():
    ser = _FakeSerial([b"error:1\nALARM:3\n"])
    with pytest.raises(DeviceAlarm, match="ALARM:3"):
        SerialTransport(ser).query("$I")
    assert ser.writes == [b"$I\n"]


def test_query_returns_complete_lines_and_consumes_its_acknowledgment():
    ser = _FakeSerial(
        [b"13 GPIO13 O1\r\n27 G", b"PIO27 O1\r\no", b"k\n", b"error:23\n"]
    )
    transport = SerialTransport(ser)

    assert transport.query("$GD") == ["13 GPIO13 O1", "27 GPIO27 O1"]
    with pytest.raises(ProtocolError, match="error:23"):
        transport.send("G90")


def test_query_bounds_total_reply_and_blocks_motion_after_overflow():
    ser = _FakeSerial([b"123456789\n"] * 410 + [b"ok\n"])
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="query reply exceeds"):
        transport.query("$GD")
    with pytest.raises(ProtocolError, match="unsynchronized"):
        transport.send("G90")

    assert ser.writes == [b"$GD\n"]


def test_regression_incomplete_ack_is_not_success() -> None:
    transport = SerialTransport(_FakeSerial([b"ok"]))

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G90")


@pytest.mark.parametrize("reply", [b"o\xffk\n", b"error:\xff\n", b"ALARM:\xff\n"])
def test_regression_corrupt_reply_cannot_acknowledge_a_command(reply) -> None:
    ser = _FakeSerial([reply + b"ok\n"])
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="Invalid UTF-8"):
        transport.send("G90")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1 Y1")

    assert ser.writes == [b"G90\n"]


@pytest.mark.parametrize("reply", [b"error:\n", b"error:nope\n", b"ALARM:x\n"])
def test_regression_malformed_terminator_does_not_restore_synchronization(
    reply,
) -> None:
    ser = _FakeSerial([reply + b"ok\n"])
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="Malformed GRBL reply"):
        transport.send("G90")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1 Y1")

    assert ser.writes == [b"G90\n"]


def test_regression_unterminated_oversized_reply_is_rejected() -> None:
    ser = _FakeSerial([b"x" * 4096])
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="reply exceeds"):
        transport.send("G90")


def test_regression_oversized_line_tail_cannot_ack_another_command() -> None:
    ser = _FakeSerial([b"x" * 4096 + b"ok\nerror:23\n"])
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="reply exceeds"):
        transport.send("G90")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1 Y1")

    assert ser.writes == [b"G90\n"]


def test_regression_unacknowledged_command_still_allows_emergency_coil_off() -> None:
    ser = _FakeSerial()
    transport = SerialTransport(ser)

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("M3 S1000")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("M5")

    assert ser.writes == [b"M3 S1000\n", b"M5\n"]


@pytest.mark.parametrize("arrival", [12.0, 13.0])
def test_regression_late_ack_does_not_count_as_success(mocker, arrival) -> None:
    ser = _FakeSerial([b"ok\n"])
    clock = SimpleNamespace(now=0.0)
    mocker.patch.object(time, "monotonic", side_effect=lambda: clock.now)

    def late_read(n):
        clock.now = arrival
        return b"ok\n"

    mocker.patch.object(ser, "read", side_effect=late_read)
    transport = SerialTransport(ser)

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G90")

    assert ser.timeout == 3.0


def test_native_read_uses_remaining_budget_and_restores_port_timeout(mocker) -> None:
    ser = _FakeSerial([b"ok\n"])
    clock = SimpleNamespace(now=0.0)
    observed = []
    mocker.patch.object(time, "monotonic", side_effect=lambda: clock.now)
    native_read = ser.read

    def read(n):
        observed.append(ser.timeout)
        clock.now += 0.1
        return native_read(n)

    mocker.patch.object(ser, "read", side_effect=read)
    transport = SerialTransport(ser)
    transport.RESPONSE_TIMEOUT_SECONDS = 0.5

    transport.send("G90")

    assert observed == [0.5]
    assert ser.timeout == 3.0


def test_native_read_failure_restores_port_timeout(mocker) -> None:
    ser = _FakeSerial()
    mocker.patch.object(ser, "read", side_effect=OSError("unplugged"))
    transport = SerialTransport(ser)
    transport.RESPONSE_TIMEOUT_SECONDS = 0.5

    with pytest.raises(OSError, match="unplugged"):
        transport.send("G90")

    assert ser.timeout == 3.0


def test_query_status_skips_corrupted_coordinate_report(mocker) -> None:
    ser = _FakeSerial([b"<Idle|WPos:1.0,2\xff.5>\n"])
    mocker.patch.object(time, "sleep")

    status = SerialTransport(ser).query_status()

    assert status == ""


@pytest.mark.parametrize("reply", [b"<Idle", b"<Idle|WPos:1.0,2"])
def test_regression_query_status_rejects_incomplete_report(reply, mocker) -> None:
    ser = _FakeSerial([reply])
    mocker.patch.object(time, "sleep")

    status = SerialTransport(ser).query_status()

    assert status == ""


@pytest.mark.parametrize("diagnostic", [b"[MSG:ready]", b"[MSG:ready -> waiting]"])
def test_query_status_accepts_report_after_diagnostic(diagnostic, mocker) -> None:
    reply = diagnostic + b"\r\n<Idle|WPos:1.0,2.0>\r\n"
    ser = _FakeSerial([reply])
    mocker.patch.object(time, "sleep")

    status = SerialTransport(ser).query_status()

    assert status == "<Idle|WPos:1.0,2.0>"


@pytest.mark.parametrize("reply", [b"ok", b"<Idle|WPos:0,0>"])
@pytest.mark.parametrize("fault_first", [True, False], ids=["before", "after"])
@pytest.mark.parametrize(
    "fault, expected_error",
    [
        (b"ALARM:1", DeviceAlarm),
        (b"error:9", ProtocolError),
        (b"ok", ProtocolError),
        (b"rst:0x1 (POWERON_RESET),boot:0x13 (SPI_FAST_FLASH_BOOT)", ProtocolError),
        (b"[MSG:RST]", ProtocolError),
        (b"Grbl 1.1 [Paw]", ProtocolError),
    ],
)
def test_fault_in_same_read_as_success_blocks_next_move(
    mocker, reply, fault_first, fault, expected_error
):
    mocker.patch.object(time, "sleep")
    first, last = (fault, reply) if fault_first else (reply, fault)
    ser = _FakeSerial([first + b"\r\n[MSG:info]\r\n" + last + b"\r\n"])
    transport = SerialTransport(ser)

    if reply == b"ok":
        first_write = b"G90\n"
        with pytest.raises(expected_error):
            transport.send("G90")
    else:
        first_write = b"?"
        with pytest.raises(expected_error):
            transport.query_status()
    for command in ("G0 X1", "M5"):
        with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
            transport.send(command)

    assert ser.writes == [first_write, b"M5\n"]


def test_status_after_rejection_skips_trailing_diagnostic(mocker) -> None:
    mocker.patch.object(time, "sleep")
    ser = _FakeSerial(
        [
            b"error:162\r\n[MSG:ERR: Read-only setting]\r\n",
            b"<Idle|WPos:0,0>\r\n",
            b"ok\r\n",
        ]
    )
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="error:162"):
        transport.send("$13=0")
    assert transport.query_status() == "<Idle|WPos:0,0>"
    transport.send("M5")

    assert ser.writes == [b"$13=0\n", b"?", b"M5\n"]


def test_only_a_fresh_status_can_confirm_idle(mocker):
    mocker.patch.object(time, "sleep")
    ser = _FakeSerial([b"ok\n<Idle>\n", b"<Run|WPos:1,0>\n", b"<Idle>\n<Run>\n"])
    transport = SerialTransport(ser)
    transport.send("G0 X2")
    ser.pending.extend(b"<Idle|WPos:0,0>\n")
    assert transport.query_status() == "<Run|WPos:1,0>"
    assert transport.query_status() == "<Run>"


@pytest.mark.parametrize(
    "prefix, tail",
    [
        (b"o", b"k"),
        (b"ok\r", b""),
        (b"ALARM:", b"1"),
        (b"Grbl ", b"4.1"),
        (b"error:", b"9"),
    ],
)
def test_fragment_of_an_unsolicited_reply_cannot_cross_the_next_write(prefix, tail):
    ser = _FakeSerial([b"ok\n" + prefix, tail + b"\n", b"error:23\n"])
    transport = SerialTransport(ser)
    with pytest.raises(HardwareError):
        transport.send("G90")
    with pytest.raises(ProtocolError, match="unsynchronized"):
        transport.send("G0 X1")
    assert ser.writes == [b"G90\n"]


@pytest.mark.parametrize("chunk_size", [1, 7, 9, 128])
@pytest.mark.parametrize(
    "trailing, error",
    [
        (b"<Run>\n", None),
        (b"<Alarm>\n", DeviceAlarm),
        (b"<Idle|WPos:1,2\xff.5>\n", ProtocolError),
        (b"<Run", ProtocolError),
    ],
)
def test_status_checks_all_queued_bytes_before_returning(
    mocker, chunk_size, trailing, error
):
    mocker.patch.object(time, "sleep")
    ser = _FakeSerial()
    native_read, native_write = ser.read, ser.write

    def write(data):
        ser.pending.extend(b"<Idle>\n" + trailing)
        return native_write(data)

    mocker.patch.object(ser, "write", side_effect=write)
    mocker.patch.object(
        ser, "read", side_effect=lambda n: native_read(min(n, chunk_size))
    )
    transport = SerialTransport(ser)
    if error is None:
        assert transport.query_status() == "<Run>"
    else:
        with pytest.raises(error):
            transport.query_status()
        with pytest.raises(ProtocolError, match="unsynchronized"):
            transport.send("G0 X1")
    assert ser.writes == [b"?"]


def test_stale_ack_in_a_second_chunk_never_confirms_a_new_command(mocker):
    ser = _FakeSerial()
    ser.pending.extend(b"[MSG:ready]\nok\n")
    native_read = ser.read
    mocker.patch.object(ser, "read", side_effect=lambda n: native_read(min(n, 12)))
    with pytest.raises(ProtocolError, match="Unexpected GRBL acknowledgment"):
        SerialTransport(ser).send("G90")
    assert ser.writes == []


def test_fragmented_error_diagnostic_is_completed_before_next_write():
    ser = _FakeSerial([b"error:162\n[MSG:", b"ERR: Read-only setting]\n", b"ok\n"])
    transport = SerialTransport(ser)
    with pytest.raises(ProtocolError, match="error:162"):
        transport.send("$13=0")
    transport.send("M5")
    assert ser.writes == [b"$13=0\n", b"M5\n"]


@pytest.mark.parametrize("cmd", ["G0 X1", "M5"])
def test_queued_reset_prevents_a_move_but_never_prevents_release(cmd):
    ser = _FakeSerial()
    ser.pending.extend(b"Grbl 1.1 [Paw]\n")
    transport = SerialTransport(ser)
    with pytest.raises(ProtocolError, match="GRBL reset"):
        transport.send(cmd)
    assert ser.writes == ([b"M5\n"] if cmd == "M5" else [])


@pytest.mark.parametrize("alarm", [b"Alarm", b"ConfigAlarm", b"Critical"])
def test_following_status_alarm_overrides_idle_and_blocks_park(mocker, alarm):
    mocker.patch.object(time, "sleep")
    ser = _FakeSerial([b"<Idle>\n<" + alarm + b"|WPos:1,2>\n"])
    transport = SerialTransport(ser)
    with pytest.raises(DeviceAlarm):
        transport.query_status()
    with pytest.raises(ProtocolError, match="unsynchronized"):
        transport.send("G0 X1")
    assert ser.writes == [b"?"]


def test_hierarchy_is_runtime_error() -> None:
    """Pre-existing `except RuntimeError` handlers up the stack must keep
    catching driver failures — the taxonomy refines, never escapes."""
    for exc in (DeviceNotFound, DeviceTimeout, ProtocolError, DeviceAlarm):
        assert issubclass(exc, HardwareError)
        assert issubclass(exc, RuntimeError)


def test_send_serializes_against_concurrent_sender(monkeypatch) -> None:
    """Two threads interleaving writes would desync GRBL's one-reply-per-
    command stream — the transport lock forces one wire interaction at a
    time."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.timing_helpers import WAIT_TIMEOUT, ObservedLock

    order: list[str] = []
    reading = threading.Event()

    class _SlowSerial(_FakeSerial):
        def write(self, data: bytes) -> int:
            order.append(f"write:{data!r}")
            return super().write(data)

        def read(self, n) -> bytes:
            # First reader parks until the main thread releases it.
            evt = events.popleft() if events else None
            if evt is not None:
                reading.set()
                assert evt.wait(timeout=WAIT_TIMEOUT)
            order.append("read")
            return super().read(n)

    events: deque[threading.Event] = deque()
    gate = threading.Event()
    events.append(gate)
    t = SerialTransport(_SlowSerial([b"ok\n", b"ok\n"]))
    lock = ObservedLock(t._lock)
    monkeypatch.setattr(t, "_lock", lock)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(t.send, "G0 X1 Y1")
        try:
            assert reading.wait(WAIT_TIMEOUT)
            second = pool.submit(t.send, "G0 X2 Y2")
            assert lock.contended.wait(WAIT_TIMEOUT)
            assert not second.done()
            assert len([o for o in order if o.startswith("write")]) == 1
        finally:
            gate.set()
        first.result(timeout=WAIT_TIMEOUT)
        second.result(timeout=WAIT_TIMEOUT)
    # Full serialization: write/read of the first completes before the
    # second's write hits the wire.
    assert order == ["write:b'G0 X1 Y1\\n'", "read", "write:b'G0 X2 Y2\\n'", "read"]


def test_close_closes_port() -> None:
    fake = _FakeSerial()
    t = SerialTransport(fake)

    t.close()

    assert fake.closed is True


# ---------- send_bounded (teardown path) ----------


def test_send_bounded_sends_when_wire_is_free() -> None:
    ser = _FakeSerial(responses=[b"ok\n"])
    t = SerialTransport(ser)

    assert t.send_bounded("M5", lock_timeout=0.05) is True
    assert b"M5\n" in ser.writes


def test_send_bounded_skips_when_wire_lock_is_held() -> None:
    # An abandoned holder (daemon killed mid-read at interpreter exit)
    # must not hang an atexit teardown — skip the command; the port
    # close is the backstop.
    import threading

    from tests.timing_helpers import WAIT_TIMEOUT

    ser = _FakeSerial(responses=[b"ok\n"])
    t = SerialTransport(ser)
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with t._lock:
            held.set()
            assert release.wait(timeout=WAIT_TIMEOUT)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(timeout=WAIT_TIMEOUT)
        assert t.send_bounded("M5", lock_timeout=0.05) is False
        assert b"M5\n" not in ser.writes
    finally:
        release.set()
        holder.join(timeout=WAIT_TIMEOUT)
    assert not holder.is_alive()


@pytest.mark.parametrize(
    "reply",
    [
        b"error:2\n",
        b"error:3\n",
        b"error: 3\n",
        b"error:23\n",
        b"error:162\n",
        b"error: 162\n",
        b"error:163\n",
    ],
)
def test_setting_rejection_raises_and_preserves_next_acknowledgment(reply):
    ser = _FakeSerial(
        [reply + b"[MSG:ERR: read-only setting]\n", b"ok\n", b"error:23\n"]
    )
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="GRBL error"):
        transport.send("$13=0")
    transport.send("M5")
    with pytest.raises(ProtocolError, match="error:23"):
        transport.send("G0 X1")

    assert ser.writes == [b"$13=0\n", b"M5\n", b"G0 X1\n"]


def test_unacknowledged_send_blocks_motion_even_if_late_ok_arrives():
    ser = _FakeSerial()
    transport = SerialTransport(ser)
    transport.send("G90", wait_ok=False)
    ser.responses.append(b"ok\n")

    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("M5")

    assert ser.writes == [b"G90\n", b"M5\n"]


def test_input_reset_and_healthy_status_cannot_restore_lost_ack_ownership(mocker):
    ser = _FakeSerial([b"o"])
    transport = SerialTransport(ser)
    mocker.patch.object(time, "sleep")
    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G90")

    transport.reset_input_buffer()
    ser.responses.append(b"<Idle|WPos:0,0>\n")
    status = transport.query_status()
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1")

    assert status == "<Idle|WPos:0,0>"
    assert ser.writes == [b"G90\n", b"?"]


@pytest.mark.parametrize("operation", ["read", "write"])
def test_serial_io_failure_blocks_followup_motion_but_allows_emergency_release(
    mocker, operation
):
    ser = _FakeSerial([b"ok\n"])
    transport = SerialTransport(ser)
    native = getattr(ser, operation)

    fault = mocker.patch.object(
        ser, operation, side_effect=OSError("serial disconnected")
    )
    with pytest.raises(OSError, match="serial disconnected"):
        transport.send("G90")
    fault.side_effect = native
    writes_after_failure = list(ser.writes)

    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("M5")

    assert ser.writes == writes_after_failure + [b"M5\n"]


def test_diagnostic_chatter_stops_at_default_twelve_second_budget(mocker):
    clock = SimpleNamespace(now=0.0)
    ser = _FakeSerial([b"[MSG:busy]\n"] * 8)
    native_read = ser.read

    def read(n):
        clock.now += ser.timeout
        return native_read(n)

    mocker.patch.object(ser, "read", side_effect=read)
    mocker.patch.object(
        transport_mod, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    transport = SerialTransport(ser)

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G90")

    assert clock.now == 12.0
    assert ser.timeout == 3.0


_REPLY_STREAM = b"[MSG:ready]\r\nok\r\nerror:23\r\nok\n"


def _fragment_reply(cuts):
    # Split arbitrarily within each response. The next response only becomes
    # available once its command has been sent.
    boundaries = [
        0,
        *sorted(cuts | {_REPLY_STREAM.index(b"error"), _REPLY_STREAM.rindex(b"ok")}),
        len(_REPLY_STREAM),
    ]
    return [_REPLY_STREAM[start:end] for start, end in pairwise(boundaries)]


@given(cuts=st.sets(st.integers(min_value=1, max_value=len(_REPLY_STREAM) - 1)))
def test_arbitrary_serial_chunking_preserves_command_reply_ownership(cuts):
    ser = _FakeSerial(_fragment_reply(cuts))
    transport = SerialTransport(ser)

    transport.send("G90")
    with pytest.raises(ProtocolError, match="error:23.*G0 X1"):
        transport.send("G0 X1")
    transport.send("M5")

    assert ser.writes == [b"G90\n", b"G0 X1\n", b"M5\n"]


def test_split_ack_can_resume_after_transient_empty_reads():
    ser = _FakeSerial([b"", b"", b"", b"[MSG:busy]\n", b"o", b"", b"", b"", b"k\n"])
    transport = SerialTransport(ser)

    transport.send("G90")

    assert ser.writes == [b"G90\n"]


def test_four_consecutive_empty_reads_refuse_late_ack():
    ser = _FakeSerial([b""] * 4 + [b"ok\n"])
    transport = SerialTransport(ser)

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G90")
    with pytest.raises(ProtocolError, match="unsynchronized; reconnect"):
        transport.send("G0 X1")

    assert ser.writes == [b"G90\n"]


@pytest.mark.parametrize(
    "native_timeout,first_budget",
    [(None, 0.3), (0.25, 0.25), (3.0, 0.3)],
    ids=["None", "0.25", "3.0"],
)
def test_partial_reads_use_remaining_budget_even_with_unbounded_serial_timeout(
    mocker, native_timeout, first_budget
):
    ser = _FakeSerial([b"o", b"k\n"])
    ser.timeout = native_timeout
    native_read = ser.read
    clock = SimpleNamespace(now=100.0)
    budgets = []
    delays = iter([0.2, 0.05])

    def read(n):
        budgets.append(ser.timeout)
        clock.now += next(delays)
        return native_read(n)

    mocker.patch.object(ser, "read", side_effect=read)
    mocker.patch.object(
        transport_mod, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    transport = SerialTransport(ser)
    transport.RESPONSE_TIMEOUT_SECONDS = 0.3

    transport.send("G90")

    assert budgets == pytest.approx([first_budget, 0.1])
    assert ser.timeout == native_timeout


def test_expiry_between_clock_checks_prevents_native_read(mocker):
    ser = _FakeSerial([b"ok\n"])
    ticks = count(1)
    mocker.patch.object(
        transport_mod, "time", SimpleNamespace(monotonic=lambda: next(ticks))
    )
    read = mocker.spy(ser, "read")
    transport = SerialTransport(ser)
    transport.RESPONSE_TIMEOUT_SECONDS = 3

    with pytest.raises(DeviceTimeout, match="GRBL not responding"):
        transport.send("G90")

    read.assert_not_called()


def test_fragmented_oversized_reply_cannot_exceed_native_read_bound():
    ser = _FakeSerial([b"x" * 4095, b"xok\n"])
    transport = SerialTransport(ser)

    with pytest.raises(ProtocolError, match="reply exceeds 4096 bytes"):
        transport.send("G90")

    assert b"".join(ser.responses) == b"ok\n"


@pytest.mark.parametrize("noise", [b"noise>\n", b"<Idle\n", b"<Idle|WPos:\xff>\n"])
def test_status_skips_invalid_frames_until_complete_valid_report(mocker, noise):
    ser = _FakeSerial([noise + b"<Run|WPos:1,2>\n"])
    mocker.patch.object(time, "sleep")

    status = SerialTransport(ser).query_status()

    assert status == "<Run|WPos:1,2>"
    assert ser.writes == [b"?"]


@pytest.mark.parametrize("native_timeout, expected_budget", [(None, 12.0), (3.0, 3.0)])
def test_status_diagnostics_exhaust_budget_without_reporting_a_position(
    mocker, native_timeout, expected_budget
):
    ser = _FakeSerial([b"[MSG:busy]\n"] * 20)
    ser.timeout = native_timeout
    native_read = ser.read
    clock = SimpleNamespace(now=0.0)

    def read(n):
        clock.now += 1.0
        return native_read(n)

    def sleep(seconds):
        clock.now += seconds

    mocker.patch.object(ser, "read", side_effect=read)
    mocker.patch.object(
        transport_mod, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    )

    status = SerialTransport(ser).query_status()

    assert status == ""
    assert clock.now == pytest.approx(expected_budget + 0.1)
    assert ser.timeout == native_timeout


def test_startup_does_not_block_on_a_quiet_port(mocker):
    ser = _FakeSerial()
    read = mocker.spy(ser, "read")

    assert SerialTransport(ser).read_startup() == ""
    read.assert_not_called()


def test_startup_returns_complete_available_banner_with_replacement_noise_ignored():
    banner = b"Grbl 1.1\n" + b"[MSG:booting]\n" * 30 + b"\xff"
    ser = _FakeSerial()
    ser.pending.extend(banner)
    transport = SerialTransport(ser)

    startup = transport.read_startup(max_bytes=256)

    assert startup == "Grbl 1.1\n" + "[MSG:booting]\n" * 30
    assert ser.writes == []


def test_status_budget_expiring_after_diagnostic_returns_no_position(mocker):
    ser = _FakeSerial([b"[MSG:busy]\n"])
    ser.timeout = 5.0
    ticks = count(1)
    mocker.patch.object(
        transport_mod,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None),
    )

    status = SerialTransport(ser).query_status()

    assert status == ""


# Check bounded reads and decoded output without fixing the exact chunk size.
