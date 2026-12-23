"""Tests for `physiclaw.core.hardware.arm` — hardware fakes.

`serial.Serial` is replaced with a `FakeSerial` that records writes and
returns scripted replies. GRBL's textual line protocol is small enough
that a few patterns cover every public method:

  - `?`          → status reply, e.g. `<Idle|WPos:0.000,0.000>`
  - any G-code   → `ok\n` or `error:N\n` or `ALARM:N\n`
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterable
from unittest.mock import Mock

import pytest
import serial as arm_serial

from physiclaw.core.hardware import arm as arm_mod
from physiclaw.core.hardware.arm import StylusArm
from physiclaw.core.hardware.device import (
    DeviceAlarm,
    DeviceNotFound,
    DeviceTimeout,
    ProtocolError,
)
from physiclaw.core.hardware.grbl import BoardProfileMismatch, FirmwareMismatch, USBPort
from physiclaw.core.hardware.solenoid import Solenoid


@pytest.fixture(autouse=True)
def usb_ports(mocker):
    return mocker.patch.object(arm_serial.tools.list_ports, "comports", return_value=[])


class FakeSerial:
    """Minimal in-memory replacement for `serial.Serial`.

    `responses` is an iterable of byte sequences returned by successive
    reads. `?` queries pull from `status_replies`, and ordinary commands
    pull from `responses`. Reads respect the requested byte count.
    """

    def __init__(
        self,
        *,
        responses: Iterable[bytes] = (),
        status_replies: Iterable[bytes] = (),
        startup_bytes: bytes = b"",
    ):
        self.writes: list[bytes] = []
        self.responses = deque(responses)
        self.status_replies = deque(status_replies)
        self._startup = startup_bytes
        self._startup_consumed = False
        self._command_written = False
        self.in_waiting = len(startup_bytes)
        self.timeout = 3.0
        self.closed = False

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        # `?` is a status query — caller will then read(in_waiting) for the response.
        if data == b"?":
            if self.status_replies:
                self._next_status = self.status_replies.popleft()
            else:
                self._next_status = b""
            self.in_waiting = len(self._next_status)
        else:
            self._command_written = True
        return len(data)

    def read(self, n: int) -> bytes:
        if not self._startup_consumed and self._startup:
            out, self._startup = self._startup[:n], self._startup[n:]
            self._startup_consumed = not self._startup
            self.in_waiting = len(self._startup)
            return out
        out = getattr(self, "_next_status", b"")
        if out:
            self._next_status = out[n:]
            self.in_waiting = len(self._next_status)
            return out[:n]
        self.in_waiting = 0
        if not self._command_written:
            return b""
        out = self.responses.popleft() if self.responses else b""
        if len(out) > n:
            self.responses.appendleft(out[n:])
        return out[:n]

    def reset_input_buffer(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _arm(
    mocker,
    *,
    responses: Iterable[bytes] = (),
    status_replies: Iterable[bytes] = (),
) -> tuple[StylusArm, FakeSerial]:
    """Build a StylusArm with FakeSerial as its serial backend, no setup()."""
    fake = FakeSerial(
        responses=list(responses),
        status_replies=list(status_replies),
    )
    mocker.patch.object(arm_serial, "Serial", return_value=fake)
    mocker.patch.object(time, "sleep")  # collapse the 2s settle
    return StylusArm(port="/dev/cu.fake"), fake


# ---------- input validation ----------


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), True, "1", 10**1000]
)
@pytest.mark.parametrize(
    "method", ["rapid_to", "_linear_move", "jog", "set_work_position", "swipe_to"]
)
def test_non_numeric_or_nonfinite_coordinates_never_touch_hardware(
    mocker, method, value
):
    arm, serial = _arm(mocker)
    with pytest.raises(ValueError, match="finite number"):
        getattr(arm, method)(value, 0)
    assert serial.writes == []


@pytest.mark.parametrize(
    "speed", [0, -1, float("nan"), float("inf"), True, "8000\nG91G0 X100"]
)
@pytest.mark.parametrize("method", ["rapid_to", "_linear_move"])
def test_invalid_feedrate_never_writes_gcode(mocker, method, speed):
    arm, serial = _arm(mocker)
    with pytest.raises(ValueError, match="speed"):
        getattr(arm, method)(1, 2, speed=speed)
    assert serial.writes == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed": "invalid"},
        {"start_dwell": -1},
        {"end_dwell": -1},
        {"start_dwell": float("nan")},
        {"end_dwell": float("inf")},
        {"end_dwell": "0.1\nM3 S1000"},
    ],
)
def test_invalid_swipe_is_rejected_before_stylus_contact(mocker, kwargs):
    arm, serial = _arm(mocker)
    with pytest.raises((ValueError, KeyError)):
        arm.swipe_to(1, 2, **kwargs)
    assert serial.writes == []


@pytest.mark.parametrize(
    "seconds", [-1, float("nan"), float("inf"), True, "0.1\nG0 X10"]
)
def test_invalid_dwell_never_writes_gcode(mocker, seconds):
    arm, serial = _arm(mocker)
    with pytest.raises(ValueError, match="seconds|dwell"):
        arm._dwell(seconds)
    assert serial.writes == []


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_relative_swipe_never_makes_contact(mocker, value):
    arm, serial = _arm(mocker)
    arm.set_direction_mapping((value, 0), (0, 1))

    with pytest.raises(ValueError, match="finite number"):
        arm.swipe("right")
    assert serial.writes == []


def test_init_uses_detected_port_when_port_omitted(mocker) -> None:
    fake = FakeSerial()
    detect_spy = mocker.patch.object(
        arm_mod,
        "detect_grbl_port",
        return_value=USBPort("/dev/cu.test", None, None, None),
    )
    serial_spy = mocker.patch.object(
        arm_serial,
        "Serial",
        return_value=fake,
    )
    mocker.patch.object(time, "sleep")

    arm = StylusArm()

    assert arm.port == "/dev/cu.test"
    detect_spy.assert_called_once()
    serial_spy.assert_called_once_with(
        "/dev/cu.test", 115200, timeout=3, write_timeout=3
    )


def test_init_raises_when_no_grbl_detected(mocker) -> None:
    # Ports exist but none answered as GRBL — manual port choice is the
    # right hint.
    mocker.patch.object(arm_mod, "detect_grbl_port", return_value=None)
    mocker.patch.object(arm_mod, "candidate_ports", return_value=["/dev/cu.usb-A"])

    with pytest.raises(DeviceNotFound, match="Specify the serial port manually"):
        StylusArm()


def test_init_hints_unplugged_board_when_no_ports_at_all(mocker) -> None:
    # No serial ports on the bus almost always means the control board
    # isn't plugged in or isn't powered — say that, not "specify port
    # manually".
    mocker.patch.object(arm_mod, "detect_grbl_port", return_value=None)
    mocker.patch.object(arm_mod, "candidate_ports", return_value=[])

    with pytest.raises(DeviceNotFound, match="plugged into USB"):
        StylusArm()


def test_init_reports_an_unusable_firmware_identity_without_sending_setup(
    mocker, usb_ports
):
    port = Mock(device="/dev/cu.board", description="CP2102N", vid=0x10C4, pid=0xEA60)
    usb_ports.return_value = [port]
    peer = FakeSerial(responses=[_GRBL_BUILD])
    mocker.patch.object(arm_serial, "Serial", return_value=peer)
    mocker.patch.object(time, "sleep")

    with pytest.raises(FirmwareMismatch, match="Paw") as exc:
        StylusArm()

    assert isinstance(exc.value, DeviceNotFound)
    assert "Specify the serial port" not in str(exc.value)
    assert peer.writes == [b"$I\n"]
    assert peer.closed


def test_init_uses_explicit_port_when_provided(mocker) -> None:
    fake = FakeSerial()
    serial_spy = mocker.patch.object(
        arm_serial,
        "Serial",
        return_value=fake,
    )
    mocker.patch.object(time, "sleep")
    detect_spy = mocker.patch.object(arm_mod, "detect_grbl_port")

    arm = StylusArm(port="/dev/cu.explicit", baudrate=9600)

    assert arm.port == "/dev/cu.explicit"
    detect_spy.assert_not_called()
    serial_spy.assert_called_once_with(
        "/dev/cu.explicit", 9600, timeout=3, write_timeout=3
    )


@pytest.mark.parametrize(
    "stage, error_type",
    [
        ("settle", RuntimeError),
        ("settle", KeyboardInterrupt),
        ("reset", OSError),
        ("reset", KeyboardInterrupt),
    ],
)
def test_regression_init_failure_closes_bounded_serial_port(mocker, stage, error_type):
    fake = FakeSerial()
    opened = mocker.patch.object(arm_serial, "Serial", return_value=fake)
    mocker.patch.object(time, "sleep")
    targets = {
        "settle": (time, "sleep"),
        "reset": (fake, "reset_input_buffer"),
    }
    target, method = targets[stage]
    mocker.patch.object(target, method, side_effect=error_type("startup failed"))

    with pytest.raises(error_type, match="startup failed"):
        StylusArm(port="/dev/cu.fake")

    opened.assert_called_once_with("/dev/cu.fake", 115200, timeout=3, write_timeout=3)
    assert fake.closed is True


def test_regression_serial_open_uses_device_error_taxonomy(mocker) -> None:
    mocker.patch.object(
        arm_serial, "Serial", side_effect=arm_serial.SerialException("busy")
    )

    with pytest.raises(DeviceNotFound, match="Cannot open GRBL.*busy"):
        StylusArm(port="/dev/cu.fake")


def test_send_writes_command_with_lf_not_crlf(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm._send("G0 X1 Y1")

    assert fake.writes[-1] == b"G0 X1 Y1\n"
    assert b"\r" not in fake.writes[-1]


def test_send_returns_immediately_when_wait_ok_false(mocker) -> None:
    arm, fake = _arm(mocker)  # no responses queued

    arm._send("G0 X0 Y0", wait_ok=False)


def test_send_skips_blank_lines_until_ok(mocker) -> None:
    arm, _ = _arm(mocker, responses=[b"\n", b"ok\n"])

    arm._send("G0 X0 Y0")


def test_send_raises_after_too_many_empty_lines(mocker) -> None:
    arm, _ = _arm(mocker, responses=[b""] * 10)

    with pytest.raises(Exception, match="GRBL not responding"):
        arm._send("G0 X0 Y0")


def test_send_raises_on_error_response(mocker) -> None:
    arm, _ = _arm(mocker, responses=[b"error:23\n"])

    with pytest.raises(Exception, match="GRBL error"):
        arm._send("G0 X0 Y0")


def test_send_raises_on_alarm_response(mocker) -> None:
    arm, _ = _arm(mocker, responses=[b"ALARM:1\n"])

    with pytest.raises(Exception, match="GRBL alarm"):
        arm._send("G0 X0 Y0")


def test_rejected_setting_does_not_desync_next_command(mocker) -> None:
    arm, _ = _arm(
        mocker,
        responses=[b"error:162\n", b"[MSG:ERR: Read-only setting]\n", b"ok\n"],
    )

    with pytest.raises(ProtocolError, match="error:162"):
        arm._send("$13=0")
    arm._send("M5")


def test_query_status_returns_status_line(mocker) -> None:
    arm, _ = _arm(
        mocker,
        status_replies=[b"<Idle|WPos:0.000,0.000>\r\n"],
    )

    line = arm._query_status()

    assert line.startswith("<")


def test_query_status_returns_empty_when_no_response(mocker) -> None:
    arm, _ = _arm(mocker, status_replies=[b""])

    assert arm._query_status() == ""


def test_wait_idle_returns_when_idle(mocker) -> None:
    arm, _ = _arm(
        mocker,
        status_replies=[b"<Idle|WPos:0.000,0.000>\n"],
    )

    arm.wait_idle()


@pytest.mark.parametrize(
    "status", [b"<NotIdle|WPos:0,0>\n", b"<Run|MSG:Idle>\n", b"<IdleExtra>\n"]
)
def test_regression_wait_idle_requires_exact_machine_state(mocker, status) -> None:
    arm, serial_port = _arm(mocker, status_replies=[status, b"<Idle>\n"])

    arm.wait_idle()

    assert serial_port.writes == [b"?", b"?"]


def test_wait_idle_polls_until_idle(mocker) -> None:
    arm, _ = _arm(
        mocker,
        status_replies=[b"<Run|WPos:1.0,1.0>\n", b"<Idle|WPos:1.0,1.0>\n"],
    )

    arm.wait_idle()


def test_wait_idle_reports_alarm_immediately(mocker) -> None:
    arm, fake = _arm(mocker, status_replies=[b"<Alarm|WPos:1,2>\n", b"<Idle>\n"])

    with pytest.raises(DeviceAlarm, match="Alarm"):
        arm.wait_idle()
    with pytest.raises(ProtocolError, match="unsynchronized"):
        arm.rapid_to(0, 0)  # Even the rig's cleanup park must wait for reconnect.

    assert fake.writes == [b"?"]


def test_wait_idle_raises_on_timeout(mocker) -> None:
    arm, _ = _arm(
        mocker,
        status_replies=[b"<Run|WPos:0,0>\n"] * 50,
    )
    # A monotonic deadline must remain independent of wall-clock adjustments.
    times = iter([0.0, 100.0, 100.0])
    mocker.patch.object(time, "monotonic", side_effect=lambda: next(times))
    mocker.patch.object(time, "time", return_value=0.0)

    with pytest.raises(RuntimeError, match="Arm not idle"):
        arm.wait_idle(timeout=1)


# ---------- position ----------


@pytest.mark.parametrize("field", ["WPos", "MPos", "WCO"])
@pytest.mark.parametrize(
    "coordinates",
    ["1,2garbage", "1,nan", "inf,2", "1,2,3junk", "1,2,3,4", "1", "1,1e999"],
)
def test_position_rejects_whole_corrupt_coordinate_field(mocker, field, coordinates):
    status = f"<Idle|{field}:{coordinates}|FS:0,0>\n".encode()
    arm, _ = _arm(mocker, status_replies=[status])
    with pytest.raises(ProtocolError, match="Cannot parse"):
        arm.position()


def test_position_rejects_overflow_in_work_offset(mocker):
    arm, _ = _arm(mocker, status_replies=[b"<Idle|MPos:1e308,0|WCO:-1e308,0>\n"])
    with pytest.raises(ProtocolError, match="Nonfinite work position"):
        arm.position()


def test_position_parses_wpos(mocker) -> None:
    arm, _ = _arm(
        mocker,
        status_replies=[b"<Idle|WPos:1.500,2.500|FS:0,0>\n"],
    )

    x, y = arm.position()

    assert x == 1.5 and y == 2.5


def test_position_falls_back_to_mpos_minus_wco(mocker) -> None:
    arm, _ = _arm(
        mocker,
        status_replies=[b"<Idle|MPos:5.000,7.000|WCO:1.000,2.000>\n"],
    )

    x, y = arm.position()

    assert x == 4.0 and y == 5.0


def test_position_uses_mpos_only_with_warning(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    arm, _ = _arm(
        mocker,
        status_replies=[b"<Idle|MPos:3.000,4.000>\n"],
    )

    with caplog.at_level(logging.WARNING, logger="physiclaw.core.hardware.arm"):
        x, y = arm.position()

    assert (x, y) == (3.0, 4.0)
    assert any("not reporting WPos" in r.getMessage() for r in caplog.records)


def test_position_raises_when_unparseable(mocker) -> None:
    arm, _ = _arm(mocker, status_replies=[b"<Idle>\n"])

    with pytest.raises(RuntimeError, match="Cannot parse position"):
        arm.position()


# ---------- setup / unlock / set_origin / return_to_origin ----------


_GRBL_BUILD = b"[VER:1.1h.20190825:]\r\n[OPT:V,15,128]\r\nok\r\n"
_PAW_BUILD = b"[VER:Paw 1.0.0:]\r\nok\r\n"
_MKS_BOARD = b"$/board=MKS-DLC32 V2.1\nok\n"
_MKS_GATE = b"$/interlock/arm_pin=NO_PIN\r\nok\r\n"
_PCW_BOARD = b"$/board=PCW-MC-01 v1.0\r\nok\r\n"
_PCW_GATE = b"$/interlock/arm_pin=gpio.27\r\nok\r\n"
_PCW_PINS = b"27 GPIO27 O1\r\nok\r\n"
_CONTROLLER_PROBE = [b"$I\n", b"$/board\n", b"?"]
_GATE_QUERY = b"$/interlock/arm_pin\n"
_PCW_CHECK = [_GATE_QUERY, b"$GD\n"]
_MOTION_SETUP = [
    b"G21\n",
    b"G90\n",
    b"G94 F8000\n",
    b"G92 X0.0 Y0.0 Z0\n",
    b"$13=0\n",
    b"$10=0\n",
    b"M5\n",
]


@pytest.mark.parametrize(
    "vid, pid, reported, expected",
    [
        (0x10C4, 0xEA60, _MKS_BOARD, "PCW-MC-01"),
        (0x1A86, 0x7523, _PCW_BOARD, "MKS-DLC32"),
    ],
)
@pytest.mark.parametrize("port", [None, r"\\.\com12"])
def test_setup_rejects_opposite_profile_before_unlock_or_origin(
    mocker, usb_ports, vid, pid, reported, expected, port
):
    backend = Mock()
    # A hub can briefly stop listing a port that is still openable by name.
    adapter = Mock(device="COM12", description="USB serial", vid=vid, pid=pid)
    backend.list_ports.side_effect = [[adapter], []]
    fake = FakeSerial(responses=[_PAW_BUILD, reported], status_replies=[b"<Alarm>\n"])
    backend.open.side_effect = (
        [FakeSerial(responses=[_PAW_BUILD]), fake] if port is None else [fake]
    )
    mocker.patch.object(time, "sleep")
    arm = StylusArm(port=port, backend=backend)

    with pytest.raises(BoardProfileMismatch, match=f"USB bridge matches {expected}"):
        arm.setup()

    assert arm.port == "COM12"
    assert fake.writes == [b"$I\n", b"$/board\n"]
    backend.list_ports.assert_called_once()
    usb_ports.assert_not_called()


@pytest.mark.parametrize(
    "reply",
    [
        b"ok\n",
        b"[MSG:Machine: PhysiClaw]\nok\n",
        b"[VER:]\nok\n",
        b"[VER:unknown:]\nok\n",
        b"[VER:1.garbage:]\nok\n",
        b"[VER:NotPaw 1.0.0:]\nok\n",
        b"[MSG:Other controller]\n[VER:Paw 1.0.0:]\nok\n",
        b"[VER:1.1h:]\n[VER:Paw 1.0.0:]\nok\n",
        b"[VER:Paw 1.0.0:][VER:1.1h:]\nok\n",
    ],
)
def test_setup_does_not_guess_firmware_from_incomplete_build_info(mocker, reply):
    arm, fake = _arm(mocker, responses=[reply], status_replies=[b"<Alarm>\n"])

    with pytest.raises(ProtocolError, match="firmware version"):
        arm.setup()

    assert fake.writes == [b"$I\n"]


@pytest.mark.parametrize(
    "statuses, expected_error",
    [
        ([b""], DeviceTimeout),
        ([b"<Run|WPos:0,0>\n"], DeviceAlarm),
        ([b"<ConfigAlarm>\n"], DeviceAlarm),
        ([b"<Alarm>\n", b"<Alarm>\n"], DeviceAlarm),
    ],
)
def test_setup_requires_idle_before_setting_origin(mocker, statuses, expected_error):
    recovery = [_MKS_GATE, b"ok\n"] if len(statuses) == 2 else []
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, _MKS_BOARD, *recovery],
        status_replies=statuses,
    )

    with pytest.raises(expected_error):
        arm.setup()

    expected = _CONTROLLER_PROBE.copy()
    if recovery:
        expected.extend([_GATE_QUERY, b"$X\n", b"?"])
    assert fake.writes == expected


@pytest.mark.parametrize(
    "vid, pid, replies, checks",
    [
        (0x10C4, 0xEA60, [_PCW_BOARD, _PCW_GATE, _PCW_PINS], _PCW_CHECK),
        (0x1A86, 0x7523, [_MKS_BOARD, _MKS_GATE], [_GATE_QUERY]),
        (0x0403, 0x6001, [_PCW_BOARD, _PCW_GATE, _PCW_PINS], _PCW_CHECK),
    ],
    ids=["pcw", "mks", "unknown-bridge"],
)
def test_setup_checks_board_and_consumes_all_replies(
    mocker, usb_ports, vid, pid, replies, checks
):
    usb_ports.return_value = [Mock(device="/dev/cu.fake", vid=vid, pid=pid)]
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, *replies]
        + [b"ok\n"] * len(_MOTION_SETUP)
        + [b"error:23\n"],
        status_replies=[b"<Idle|WPos:0,0,0|FS:0,0>\r\n"],
    )

    assert arm.setup() == "Paw 1.0.0"
    assert fake.writes == [*_CONTROLLER_PROBE, *checks, *_MOTION_SETUP]
    with pytest.raises(ProtocolError, match="error:23"):
        arm.rapid_to(1, 2)


@pytest.mark.parametrize(
    "initial",
    [
        b"<Idle|MPos:0,0,0>",
        b"<Idle|FS:0,>",
        b"<Idle|FS:0,750>",
        b"<Idle|FS:0,0|FS:0,0>",
        b"<Idle|FS:0,0| FS:0,750>",
    ],
)
def test_setup_releases_and_rechecks_uncertain_pwm_before_motion(mocker, initial):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, _MKS_BOARD, _MKS_GATE]
        + [b"ok\n"] * (1 + len(_MOTION_SETUP)),
        status_replies=[initial + b"\n", b"<Idle|MPos:0,0,0|FS:0,0>\n"],
    )
    arm.setup()
    assert fake.writes == [
        *_CONTROLLER_PROBE,
        _GATE_QUERY,
        b"M5\n",
        b"?",
        *_MOTION_SETUP,
    ]


@pytest.mark.parametrize(
    "after_release",
    [
        b"<Idle|FS:0,750>",
        b"<Idle>",
        b"<Idle|FS:0,0extra>",
        b"<Idle|FS:0,0|FS:0,0>",
        b"<Idle|FS:0,0|FS:0,750>",
        b"<Alarm|FS:0,0>",
        b"<Run|FS:0,0>",
    ],
)
def test_setup_refuses_unconfirmed_release_before_setting_origin(mocker, after_release):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, _PCW_BOARD, _PCW_GATE, _PCW_PINS, b"ok\n"],
        status_replies=[b"<Idle|MPos:0,0,0|FS:0,750>\n", after_release + b"\n"],
    )
    with pytest.raises(DeviceAlarm, match="release"):
        arm.setup()
    assert fake.writes == [*_CONTROLLER_PROBE, *_PCW_CHECK, b"M5\n", b"?"]


@pytest.mark.parametrize(
    "replies, error",
    [
        ([b"ok\n"], ProtocolError),
        ([_MKS_BOARD, _PCW_GATE], ProtocolError),
        ([_PCW_BOARD, b"$/interlock/arm_pin=gpio.26\nok\n"], ProtocolError),
        ([_PCW_BOARD, _PCW_GATE, b"27 GPIO27 O0\nok\n"], DeviceAlarm),
        ([_PCW_BOARD, _PCW_GATE, b"26 GPIO26 O1\nok\n"], ProtocolError),
        ([_PCW_BOARD, _PCW_GATE, b"26 GPIO26 O1\n27 GPIO27 O1\nok\n"], ProtocolError),
        ([_PCW_BOARD, _PCW_GATE, b"27  GPIO27 O1\nok\n"], ProtocolError),
        ([_PCW_BOARD, _PCW_GATE, b"27 GPIO27 O1\n27 GPIO27 O0\nok\n"], ProtocolError),
    ],
)
def test_setup_stops_on_missing_board_or_mismatched_gate(mocker, replies, error):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, *replies],
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    with pytest.raises(error):
        arm.setup()

    assert set(fake.writes) <= set(_CONTROLLER_PROBE + _PCW_CHECK)


@pytest.mark.parametrize("board", [_PCW_BOARD, b"$/board=Unknown\nok\n"])
def test_setup_never_auto_unlocks_pcw_or_unknown_actuators(mocker, board):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, board],
        status_replies=[b"<Alarm|WPos:0,0>\n"],
    )

    with pytest.raises(DeviceAlarm):
        arm.setup()

    assert fake.writes == _CONTROLLER_PROBE


@pytest.mark.parametrize(
    "label", ["unconfigured", "PCW-MC-01-v1.0", "MKS-DLC32 custom"]
)
def test_idle_unknown_profile_cannot_bypass_the_gate(mocker, label):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, f"$/board={label}\nok\n".encode()],
        status_replies=[b"<Idle>\n"],
    )
    with pytest.raises(ProtocolError, match="Unrecognized board profile"):
        arm.setup()
    assert fake.writes == _CONTROLLER_PROBE


def test_known_mks_profile_can_unlock_after_alarm_and_must_recheck_idle(mocker):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, _MKS_BOARD, _MKS_GATE]
        + [b"ok\n"] * (1 + len(_MOTION_SETUP)),
        status_replies=[b"<Alarm>\n", b"<Idle|MPos:0,0,0|FS:0,0>\n"],
    )
    arm.setup()
    assert fake.writes == [
        *_CONTROLLER_PROBE,
        _GATE_QUERY,
        b"$X\n",
        b"?",
        *_MOTION_SETUP,
    ]


@pytest.mark.parametrize(
    ("gate_reply", "error"),
    [
        (_PCW_GATE, DeviceAlarm),
        (b"ok\n", ProtocolError),
        (b"error:3\n", ProtocolError),
        (b"error:152\n", ProtocolError),
        (b"$/interlock/arm_pin=\nok\n", ProtocolError),
        (b"$/interlock/arm_pin=NO_PIN\nerror:3\n", ProtocolError),
        (b"$/interlock/arm_pin=NO_PIN\n" + _PCW_GATE, ProtocolError),
    ],
)
def test_paw_mks_label_cannot_override_an_interlock_or_query_fault(
    mocker, gate_reply, error
):
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, _MKS_BOARD, gate_reply],
        status_replies=[b"<Alarm>\n"],
    )
    with pytest.raises(error):
        arm.setup()
    assert fake.writes == [*_CONTROLLER_PROBE, _GATE_QUERY]


@pytest.mark.parametrize(
    "build",
    [_GRBL_BUILD, b"[VER:1.1h.20190825:Paw 1.0.0]\nok\n"],
    ids=["classic", "user-suffix-mentions-paw"],
)
def test_setup_rejects_classic_grbl_before_unlock_or_settings(mocker, build):
    arm, fake = _arm(mocker, responses=[build], status_replies=[b"<Alarm>\n"])

    with pytest.raises(ProtocolError, match="Unsupported firmware version"):
        arm.setup()

    assert fake.writes == [b"$I\n"]


@pytest.mark.parametrize(
    "command, error", [(b"$13=0\n", b"error:162\n"), (b"$10=0\n", b"error:3\n")]
)
def test_setup_requires_position_reporting_settings(mocker, command, error):
    index = _MOTION_SETUP.index(command)
    arm, fake = _arm(
        mocker,
        responses=[_PAW_BUILD, _MKS_BOARD, _MKS_GATE] + [b"ok\n"] * index + [error],
        status_replies=[b"<Idle|MPos:0,0,0|FS:0,0>\n"],
    )

    with pytest.raises(ProtocolError, match="GRBL error"):
        arm.setup()

    assert fake.writes == [*_CONTROLLER_PROBE, _GATE_QUERY, *_MOTION_SETUP[: index + 1]]


def test_unlock_sends_X(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm.unlock()

    assert any(b"$X" in w for w in fake.writes)


def test_set_origin_sends_G92(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm.set_origin()

    assert any(b"G92" in w for w in fake.writes)


def test_set_work_position_sends_G92_with_coords(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm.set_work_position(-1.0, -1.0)

    assert any(b"G92 X-1.000 Y-1.000 Z0" in w for w in fake.writes)


def test_return_to_origin_fast_moves_and_waits(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"],
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.return_to_origin()

    assert any(b"X0.000Y0.000" in w for w in fake.writes)


# ---------- direction mapping ----------


def test_set_direction_mapping_builds_8_directions() -> None:
    arm = StylusArm.__new__(StylusArm)  # bypass __init__
    arm.set_direction_mapping(right_vec=(1.0, 0.0), down_vec=(0.0, 1.0))

    # 8 cardinal + diagonal entries.
    assert arm.MOVE_DIRECTIONS is not None
    assert set(arm.MOVE_DIRECTIONS.keys()) == {
        "right",
        "left",
        "bottom",
        "top",
        "top-left",
        "top-right",
        "bottom-left",
        "bottom-right",
    }
    assert arm.MOVE_DIRECTIONS["right"] == (1.0, 0.0)
    assert arm.MOVE_DIRECTIONS["left"] == (-1.0, -0.0)
    assert arm.MOVE_DIRECTIONS["bottom"] == (0.0, 1.0)
    assert arm.MOVE_DIRECTIONS["top"] == (-0.0, -1.0)


# ---------- solenoid / motion primitives ----------


# Solenoid contact mechanics (strike / hold / release) are unit-tested in
# test_solenoid.py. Here we only verify the arm composes a Solenoid bound to
# its own transport and that the gestures drive it onto the wire.


def test_arm_owns_a_solenoid_bound_to_its_transport(mocker) -> None:
    arm, _ = _arm(mocker)

    assert isinstance(arm.solenoid, Solenoid)
    # Bound to this arm's send/dwell so solenoid G-code flows over its serial.
    assert arm.solenoid._send == arm._send
    assert arm.solenoid._dwell == arm._dwell


def test_lift_stylus_releases_the_solenoid(mocker) -> None:
    arm, _ = _arm(mocker)
    arm.solenoid = mocker.MagicMock()

    arm.lift_stylus()

    assert isinstance(arm.solenoid.release, Mock)
    arm.solenoid.release.assert_called_once_with()


def test_dwell_emits_G4(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm._dwell(0.5)

    assert any(b"G4 P0.5" in w for w in fake.writes)


def test_short_dwell_does_not_send_exponent_notation(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm._dwell(1e-5)

    assert fake.writes == [b"G4 P0.00001\n"]


def test_rapid_to_emits_G0(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm.rapid_to(1.5, 2.5)

    assert fake.writes == [b"G90G0 X1.500Y2.500\n"]


def test_explicit_travel_speed_uses_feed_controlled_motion(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm.rapid_to(1.5, 2.5, speed=5000)

    assert fake.writes == [b"G90G1 X1.500Y2.500F5000\n"]


def test_linear_move_emits_G1(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"])

    arm._linear_move(0.0, 1.0)

    assert any(b"G1 X0.000Y1.000" in w for w in fake.writes)


def test_jog_preserves_alarm_when_absolute_restore_is_blocked(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ALARM:1\nok\n"])

    with pytest.raises(DeviceAlarm, match="ALARM:1"):
        arm.jog(1, 0)
    with pytest.raises(ProtocolError, match="unsynchronized"):
        arm.rapid_to(0, 0)

    assert fake.writes == [b"G91G0 X1.000Y0.000\n"]


def test_jog_emits_relative_G0_then_restores_absolute(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 2,  # G91G0 jog + G90 restore
        status_replies=[b"<Idle|WPos:0,0>\n"],  # wait_idle
    )

    arm.jog(15.0, -15.0)

    written = b"".join(fake.writes)
    assert b"G91G0 X15.000Y-15.000" in written
    # G90 must follow the jog so relative mode can't leak into later moves.
    assert written.index(b"G91G0") < written.index(b"G90\n")
    assert b"?" in written  # settled via wait_idle


# ---------- public gestures ----------


def test_tap_strikes_solenoid(mocker) -> None:
    arm, fake = _arm(
        mocker,
        # _strike (M3 S1000, G4, M5, G4 rebound) = 4 ok's, then wait_idle.
        responses=[b"ok\n"] * 4,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.tap()

    written = b"".join(fake.writes)
    assert b"M3 S1000" in written
    assert b"G4 P0.08" in written  # TAP_DURATION
    assert b"M5" in written
    assert b"G4 P0.2" in written  # spring-rebound dwell before any next move


def test_tap_uses_requested_contact_duration(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 4,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.tap(duration=0.15)

    written = b"".join(fake.writes)
    assert b"G4 P0.15" in written
    assert b"M5" in written
    assert b"G4 P0.2" in written


def test_double_tap_fires_two_strikes(mocker) -> None:
    arm, fake = _arm(
        mocker,
        # M3/dwell/M5/dwell × 2 = 8 ok's, then status.
        responses=[b"ok\n"] * 8,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.double_tap()

    # Two strikes, a short contact-breaking gap between them, and one full
    # spring-clear release at the end (so a following move can't drag).
    strike_count = sum(1 for w in fake.writes if w == b"M3 S1000\n")
    gap_count = sum(1 for w in fake.writes if w == b"G4 P0.1\n")
    release_count = sum(1 for w in fake.writes if w == b"G4 P0.2\n")
    assert strike_count == 2
    assert (
        gap_count == 1
    )  # brief inter-tap lift (DOUBLE_TAP_GAP_MS), not a full release
    assert release_count == 1  # full spring-clear only after the second strike


def test_long_press_strikes_and_holds(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 6,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.long_press()

    written = b"".join(fake.writes)
    assert b"M3 S1000" in written  # strike
    assert b"M3 S750" in written  # hold current (HOLD_S)
    assert b"G4 P1.2" in written  # LONG_PRESS_DURATION
    assert b"G4 P0.2" in written  # spring-rebound dwell on release


def test_swipe_holds_solenoid_across_linear_move(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"] * 7)
    arm.set_direction_mapping(right_vec=(1.0, 0.0), down_vec=(0.0, 1.0))

    arm.swipe("right", speed="fast")

    written = b"".join(fake.writes)
    # Swipe strikes then drops to the unified HOLD_S (S750) for the slide.
    assert b"M3 S1000" in written  # strike to make contact
    assert b"M3 S750" in written  # held at HOLD_S during the slide
    assert b"G91G1" in written
    assert b"F10000" in written  # fast speed
    assert written.rfind(b"M5") > written.rfind(b"G91G1")  # release after slide
    assert written.rfind(b"G4 P0.2") > written.rfind(b"M5")  # rebound before park


def test_swipe_raises_when_directions_unset(mocker) -> None:
    arm, _ = _arm(mocker, responses=[])

    with pytest.raises(RuntimeError, match="MOVE_DIRECTIONS not set"):
        arm.swipe("right")


def test_swipe_to_presses_slides_to_endpoint_releases(mocker) -> None:
    # press(3) + G1 linear(1) + release(2) = 6 ok's, then wait_idle.
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 6,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.swipe_to(12.5, -4.0, speed="slow")

    written = b"".join(fake.writes)
    assert b"M3 S1000" in written  # strike to make contact
    assert b"M3 S750" in written  # held at HOLD_S during the slide
    assert b"G1 X12.500Y-4.000" in written  # slide to the mm endpoint
    assert b"F3000" in written  # slow speed
    assert written.rfind(b"M5") > written.rfind(b"G1 X12.500")  # release after slide
    assert written.rfind(b"G4 P0.2") > written.rfind(b"M5")  # rebound before park


def test_swipe_to_start_dwell_anchors_touch_before_slide(mocker) -> None:
    # press(3) + start-dwell G4(1) + G1 linear(1) + release(2) = 7 ok's.
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 7,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.swipe_to(12.5, -4.0, speed="fast", start_dwell=0.08)

    written = b"".join(fake.writes)
    # The anchoring dwell holds contact at the start BEFORE the slide begins —
    # so iOS registers the edge touch-down before the drag arms the pop.
    assert b"G4 P0.08" in written
    assert written.find(b"G4 P0.08") < written.rfind(b"G1 X12.500")


def test_swipe_to_end_dwell_holds_endpoint_before_release(mocker) -> None:
    # press(3) + G1 linear(1) + end-dwell G4(1) + release(2) = 7 ok's.
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 7,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )

    arm.swipe_to(12.5, -4.0, speed="medium", end_dwell=0.6)

    written = b"".join(fake.writes)
    # The endpoint hold sits between the slide and the release — the
    # pause iOS reads as "open the app switcher" instead of "go home".
    assert b"G4 P0.6" in written
    assert written.find(b"G4 P0.6") > written.find(b"G1 X12.500")
    assert written.find(b"G4 P0.6") < written.rfind(b"M5")


def test_move_emits_relative_fast_move(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 2,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )
    arm.set_direction_mapping(right_vec=(1.0, 0.0), down_vec=(0.0, 1.0))

    arm.move("right", "small")

    written = b"".join(fake.writes)
    assert b"G91G0" in written
    assert b"X3" in written  # small distance = 3mm


def test_move_normalizes_diagonal(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"ok\n"] * 2,
        status_replies=[b"<Idle|WPos:0,0>\n"],
    )
    arm.set_direction_mapping(right_vec=(1.0, 0.0), down_vec=(0.0, 1.0))

    arm.move("top-right", "medium")

    # Diagonal distance should be normalized to 8mm magnitude.
    written = b"".join(fake.writes)
    # Each axis gets 8/sqrt(2) ≈ 5.657 mm.
    assert b"5.657" in written or b"-5.657" in written


def test_move_raises_when_directions_unset(mocker) -> None:
    arm, _ = _arm(mocker, responses=[])

    with pytest.raises(RuntimeError, match="MOVE_DIRECTIONS not set"):
        arm.move("right")


def test_close_releases_coil_and_closes_serial(mocker) -> None:
    arm, fake = _arm(mocker, responses=[b"ok\n"] * 2)

    arm.close()

    assert any(w == b"M5\n" for w in fake.writes)  # coil released
    assert fake.closed is True


def test_close_swallows_coil_release_failure(mocker) -> None:
    arm, fake = _arm(
        mocker,
        responses=[b"error:1\n"],  # M5 release errors
    )

    # Even if the release errors, close() must not raise.
    arm.close()

    assert fake.closed is True


def test_regression_close_interrupt_still_releases_serial_port(mocker) -> None:
    arm, fake = _arm(mocker)
    mocker.patch.object(fake, "write", side_effect=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        arm.close()

    assert fake.closed is True
