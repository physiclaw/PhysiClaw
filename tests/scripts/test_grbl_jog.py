"""GRBL diagnostic protocol and motion polling without serial hardware."""

import sys

import pytest
import serial as grbl_jog_serial

from scripts import grbl_jog as jog
from scripts import grbl_protocol


def test_main_runs_balanced_motion_phases_and_closes_port(
    diagnostic_device, monkeypatch, mocker, mks_reply
):
    serial = diagnostic_device(jog, responder=mks_reply)
    mocker.patch.object(grbl_jog_serial, "Serial", return_value=serial)
    mocker.patch.object(jog, "configure_console")
    monkeypatch.setattr(
        sys, "argv", ["diagnostic", "--port", "FAKE", "--loops", "1", "--dist", "2"]
    )

    result = jog.main()

    assert result == 0
    assert [command for command in serial.writes if command.startswith(b"G91")] == [
        b"G91G1 X2.000Y0.000F1000\n",
        b"G91G1 X-2.000Y0.000F1000\n",
        b"G91G1 X0.000Y2.000F1000\n",
        b"G91G1 X0.000Y-2.000F1000\n",
        b"G91G1 X2.000Y2.000F1000\n",
        b"G91G1 X-2.000Y-2.000F1000\n",
        b"G91G1 X2.000Y-2.000F1000\n",
        b"G91G1 X-2.000Y2.000F1000\n",
    ]
    assert serial.writes[:11] == [
        b"$I\n",
        b"$/board\n",
        b"?",
        b"$/interlock/arm_pin\n",
        b"G21\n",
        b"G90\n",
        b"G94 F8000\n",
        b"G92 X0.0 Y0.0 Z0\n",
        b"$13=0\n",
        b"$10=0\n",
        b"M5\n",
    ]
    assert serial.closed


@pytest.mark.parametrize(
    "args",
    [
        ["--dist", "nan"],
        ["--dist", "inf"],
        ["--dist", "0"],
        ["--feed", "0"],
        ["--feed", "-1"],
        ["--loops", "0"],
    ],
)
def test_invalid_motion_options_fail_before_opening_a_port(monkeypatch, mocker, args):
    connect = mocker.patch.object(grbl_protocol, "connect")
    monkeypatch.setattr(sys, "argv", ["diagnostic", *args])

    with pytest.raises(SystemExit) as exc:
        jog.main()

    assert exc.value.code == 2
    connect.assert_not_called()


def test_slow_requested_feed_gets_enough_time_to_finish(
    diagnostic_device, monkeypatch, mocker, mks_reply
):
    serial = diagnostic_device(jog, responder=mks_reply)
    mocker.patch.object(grbl_jog_serial, "Serial", return_value=serial)
    mocker.patch.object(jog, "configure_console")
    idle = mocker.patch.object(jog, "wait_idle")
    monkeypatch.setattr(
        sys,
        "argv",
        ["diagnostic", "--port", "FAKE", "--loops", "1", "--dist", "2", "--feed", "1"],
    )

    assert jog.main() == 0

    assert idle.call_args_list[0].kwargs["timeout"] == pytest.approx(125)
    assert idle.call_args_list[4].kwargs["timeout"] == pytest.approx(2**0.5 * 120 + 5)
    assert b"G91G1 X2.000Y0.000F1\n" in serial.writes


def test_failed_coil_release_blocks_every_jog(
    diagnostic_device, monkeypatch, mocker, mks_reply
):
    def respond(command):
        return [b"error:23\n"] if command == b"M5\n" else mks_reply(command)

    serial = diagnostic_device(jog, responder=respond)
    mocker.patch.object(grbl_jog_serial, "Serial", return_value=serial)
    mocker.patch.object(jog, "configure_console")
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--port", "FAKE"])
    with pytest.raises(RuntimeError, match="M5"):
        jog.main()
    assert not any(cmd.startswith(b"G91") for cmd in serial.writes)
    assert serial.closed


@pytest.mark.parametrize(
    "status", [b"<NotIdle>\n", b"<Run|MSG:Idle>\n", b"<IdleExtra>\n"]
)
def test_regression_wait_idle_requires_exact_state(diagnostic_device, status):
    serial = diagnostic_device(jog, [status, b"<Idle|WPos:0,0>\n"])

    jog.wait_idle(serial)

    assert serial.writes == [b"?", b"?"]


def test_wait_idle_bounds_last_native_status_read(diagnostic_device):
    serial = diagnostic_device(jog)

    with pytest.raises(RuntimeError, match="not idle after"):
        jog.wait_idle(serial, timeout=0.5)

    assert serial.clock.now == pytest.approx(0.55)
    assert serial.read_timeouts == [0.5]
    assert serial.timeout == 3
