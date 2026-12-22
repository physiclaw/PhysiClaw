"""Bounded solenoid diagnostics and emergency coil-off attempts use a fake wire."""

import sys

import pytest
import serial as grbl_solenoid_test_serial

from scripts import grbl_protocol
from scripts import grbl_solenoid_test as solenoid


@pytest.fixture
def diagnostic_run(diagnostic_device, monkeypatch, mocker, mks_reply):
    def make(
        *args,
        fail_command=None,
        failure_reply=b"error:23\n",
        dwell_seconds=0,
        cleanup_reply=b"ok\n",
    ):
        serial = diagnostic_device(solenoid)
        activated = False

        def respond(command):
            nonlocal activated
            if command.startswith(b"M3"):
                activated = True
            if command == b"M5\n" and activated:
                return [cleanup_reply]
            if command == fail_command:
                return [failure_reply]
            return mks_reply(command)

        serial.responder = respond
        read = serial.read
        pending_dwell = 0.0
        write = serial.write

        def timed_write(command):
            nonlocal pending_dwell
            if command == b"G4 P20.000\n":
                pending_dwell = dwell_seconds
            return write(command)

        def timed_read(size):
            nonlocal pending_dwell
            if pending_dwell > 0:
                elapsed = min(pending_dwell, serial.timeout)
                pending_dwell -= elapsed
                serial.clock.sleep(elapsed)
                return b""
            return read(size)

        mocker.patch.object(serial, "write", side_effect=timed_write)
        mocker.patch.object(serial, "read", side_effect=timed_read)
        mocker.patch.object(grbl_solenoid_test_serial, "Serial", return_value=serial)
        mocker.patch.object(solenoid, "configure_console")
        monkeypatch.setattr(sys, "argv", ["diagnostic", "--port", "FAKE", *args])
        return serial

    return make


@pytest.mark.parametrize("command", [b"M3 S1000\n", b"G4 P0.080\n", b"M3 S150\n"])
def test_main_command_failure_attempts_m5_and_closes_port(diagnostic_run, command):
    serial = diagnostic_run("--taps", "1", fail_command=command)

    with pytest.raises(RuntimeError, match="GRBL error"):
        solenoid.main()

    assert serial.writes[-1] == b"M5\n"
    assert serial.closed


def test_main_unacknowledged_activation_still_attempts_m5(diagnostic_run):
    serial = diagnostic_run(
        "--taps", "1", fail_command=b"M3 S1000\n", failure_reply=b""
    )

    with pytest.raises(RuntimeError, match="no reply to: M3 S1000"):
        solenoid.main()

    assert serial.writes[-1] == b"M5\n"
    assert serial.closed


def test_main_corrupt_activation_reply_still_attempts_m5(diagnostic_run):
    serial = diagnostic_run(
        "--taps", "1", fail_command=b"M3 S1000\n", failure_reply=b"o\xffk\n"
    )

    with pytest.raises(UnicodeDecodeError):
        solenoid.main()

    assert serial.writes[-1] == b"M5\n"
    assert serial.closed


def test_main_partial_activation_write_still_attempts_m5(diagnostic_run, mocker):
    serial = diagnostic_run("--taps", "1")
    write = serial.write

    def fail_after_activation(command):
        written = write(command)
        if command == b"M3 S1000\n":
            raise OSError("disconnected after activation write")
        return written

    mocker.patch.object(serial, "write", side_effect=fail_after_activation)

    with pytest.raises(OSError, match="disconnected after activation write"):
        solenoid.main()

    assert serial.writes[-2:] == [b"M3 S1000\n", b"M5\n"]
    assert serial.closed


def test_main_keep_on_interruption_attempts_m5_and_closes_port(diagnostic_run, mocker):
    serial = diagnostic_run("--keep-on", "5")

    def interrupt_hold(seconds):
        if seconds == 5:
            raise KeyboardInterrupt
        serial.clock.sleep(seconds)

    mocker.patch("scripts.grbl_solenoid_test.time.sleep", side_effect=interrupt_hold)

    with pytest.raises(KeyboardInterrupt):
        solenoid.main()

    assert serial.writes[-2:] == [b"M3 S1000\n", b"M5\n"]
    assert serial.closed


def test_main_long_dwell_keeps_response_margin_and_finishes_off(diagnostic_run):
    serial = diagnostic_run("--taps", "0", "--hold", "20", dwell_seconds=20)

    result = solenoid.main()

    assert result == 0
    assert serial.writes[-4:] == [b"M3 S150\n", b"G4 P20.000\n", b"M5\n", b"M5\n"]
    assert serial.clock.now >= 20
    assert serial.closed


def test_main_cleanup_failure_preserves_activation_error_and_closes_port(
    diagnostic_run,
):
    serial = diagnostic_run(
        "--taps", "1", fail_command=b"M3 S1000\n", cleanup_reply=b"error:9\n"
    )

    with pytest.raises(RuntimeError, match="M3 S1000.*error:23"):
        solenoid.main()

    assert serial.writes[-1] == b"M5\n"
    assert serial.closed


def test_main_keep_on_success_turns_off_before_return(diagnostic_run):
    serial = diagnostic_run("--keep-on", "5")

    result = solenoid.main()

    assert result == 0
    assert serial.writes == [
        b"$I\n",
        b"$/board\n",
        b"?",
        b"$/interlock/arm_pin\n",
        b"M5\n",
        b"M3 S1000\n",
        b"M5\n",
        b"M5\n",
    ]
    assert serial.closed


@pytest.mark.parametrize(
    "args",
    [
        ["--laser"],
        ["--taps", "-1"],
        ["--tap-ms", "151"],
        ["--settle-ms", "151"],
        ["--gap", "nan"],
        ["--hold", "inf"],
        ["--keep-on", "inf"],
        ["--s-hit", "1001"],
        ["--s-hold", "1000"],
        ["--s-hit", "500", "--s-hold", "500"],
    ],
)
def test_invalid_options_fail_before_opening_a_port(monkeypatch, mocker, args):
    connect = mocker.patch.object(grbl_protocol, "connect")
    monkeypatch.setattr(sys, "argv", ["diagnostic", *args])

    with pytest.raises(SystemExit) as exc:
        solenoid.main()

    assert exc.value.code == 2
    connect.assert_not_called()


def test_main_zero_hold_skips_long_activation(diagnostic_run):
    serial = diagnostic_run("--taps", "0", "--hold", "0")

    result = solenoid.main()

    assert result == 0
    assert not any(command.startswith(b"M3") for command in serial.writes)
    assert serial.writes[-1] == b"M5\n"
    assert serial.closed
