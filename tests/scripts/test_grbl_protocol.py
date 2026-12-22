"""Shared wire contracts exercised through both diagnostic scripts."""

import sys
from types import SimpleNamespace

import pytest
import serial as pyserial

from physiclaw.core.hardware.grbl import FirmwareMismatch
from scripts import grbl_jog, grbl_protocol


def _mock_port(mocker, description="USB CP210"):
    port = SimpleNamespace(device="FAKE", description=description, vid=0x10C4)
    mocker.patch.object(pyserial.tools.list_ports, "comports", return_value=[port])


def test_connect_probes_paw_and_drains_banner(diagnostic_device, mocker, mks_reply):
    probe = diagnostic_device(grbl_jog, responder=mks_reply)
    banner = b"Grbl 1.1 [Paw]\r\n"
    port = diagnostic_device(grbl_jog, [banner], responder=mks_reply)
    _mock_port(mocker)
    open_port = mocker.patch.object(pyserial, "Serial", side_effect=[probe, port])

    connected = grbl_protocol.connect(None, grbl_jog.log)

    assert probe.writes == [b"$I\n"]
    assert probe.closed
    assert port.read_sizes[0] == len(banner)
    assert not port.replies
    assert connected is port
    assert open_port.call_args_list == [
        mocker.call("FAKE", 115200, timeout=2, write_timeout=2),
        mocker.call("FAKE", 115200, timeout=3, write_timeout=3),
    ]


@pytest.mark.parametrize(
    ("description", "reason"),
    [
        ("Bluetooth", "No Paw controller responded"),
        ("Unknown USB device", "unsupported firmware"),
    ],
)
def test_connect_auto_detection_without_supported_controller_fails_cleanly(
    diagnostic_device, mocker, description, reason
):
    probe = diagnostic_device(grbl_jog, responder=lambda _: [b"[VER:1.1h:]\nok\n"])
    _mock_port(mocker, description)
    mocker.patch.object(pyserial, "Serial", return_value=probe)

    with pytest.raises(SystemExit, match=reason):
        grbl_protocol.connect(None, grbl_jog.log)
    assert probe.writes == ([] if description == "Bluetooth" else [b"$I\n"])


def test_connect_skips_unopenable_candidate(diagnostic_device, mocker):
    diagnostic_device(grbl_jog)
    _mock_port(mocker)
    mocker.patch.object(pyserial, "Serial", side_effect=OSError("port busy"))

    with pytest.raises(SystemExit, match="No Paw controller responded"):
        grbl_protocol.connect(None, grbl_jog.log)


def test_connect_does_not_block_for_a_missing_banner(
    diagnostic_device, mocker, mks_reply
):
    def respond(command):
        if command == b"$I\n":
            assert not port.read_sizes
        return mks_reply(command)

    port = diagnostic_device(grbl_jog, responder=respond)
    mocker.patch.object(pyserial, "Serial", return_value=port)

    grbl_protocol.connect("FAKE", grbl_jog.log).close()
    assert port.closed


def test_connect_retries_only_identity_after_discarded_line(
    diagnostic_device, mocker, mks_reply
):
    def respond(command):
        if len(port.writes) == 1:
            return [b"error:1\n"]
        return mks_reply(command)

    port = diagnostic_device(grbl_jog, responder=respond)
    mocker.patch.object(pyserial, "Serial", return_value=port)

    grbl_protocol.connect("FAKE", grbl_jog.log).close()
    assert port.writes == [
        b"$I\n",
        b"$I\n",
        b"$/board\n",
        b"?",
        b"$/interlock/arm_pin\n",
    ]


@pytest.mark.parametrize("stage", ["read", "reset_input_buffer"])
def test_connect_initialization_failure_closes_open_handle(
    diagnostic_device, mocker, stage, mks_reply
):
    serial = diagnostic_device(grbl_jog, [b"Grbl ready\n"], responder=mks_reply)
    mocker.patch.object(pyserial, "Serial", return_value=serial)
    mocker.patch.object(serial, stage, side_effect=OSError("startup failed"))

    with pytest.raises(OSError, match="startup failed"):
        grbl_protocol.connect("FAKE", grbl_jog.log)

    assert serial.closed


def test_connect_interrupted_settle_closes_open_handle(diagnostic_device, mocker):
    serial = diagnostic_device(grbl_jog)
    mocker.patch.object(pyserial, "Serial", return_value=serial)
    mocker.patch("scripts.grbl_protocol.time.sleep", side_effect=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        grbl_protocol.connect("FAKE", grbl_jog.log)

    assert serial.closed


def test_legacy_firmware_is_rejected_before_unlock_or_actuation(
    diagnostic_script, diagnostic_device, monkeypatch, mocker
):
    serial = diagnostic_device(
        diagnostic_script, responder=lambda _: [b"[VER:1.1h:]\nok\n"]
    )
    mocker.patch.object(pyserial, "Serial", return_value=serial)
    mocker.patch.object(diagnostic_script, "configure_console")
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--port", "FAKE"])

    with pytest.raises(RuntimeError, match="Paw firmware required"):
        diagnostic_script.main()
    assert serial.writes == [b"$I\n"]
    assert serial.closed


def test_diagnostic_wrong_board_cannot_unlock(diagnostic_device, mocker, mks_reply):
    probe = diagnostic_device(grbl_jog, responder=mks_reply)
    serial = diagnostic_device(grbl_jog, responder=mks_reply)
    pcw = SimpleNamespace(device="COM12", vid=0x10C4, pid=0xEA60, description="CP2102N")
    mocker.patch.object(pyserial.tools.list_ports, "comports", side_effect=[[pcw], []])
    mocker.patch.object(pyserial, "Serial", side_effect=[probe, serial])

    with pytest.raises(FirmwareMismatch, match="PCW-MC-01"):
        grbl_protocol.connect(None, grbl_jog.log)

    assert serial.closed
    assert serial.writes == [b"$I\n", b"$/board\n"]


def test_mks_unlock_requires_a_fresh_idle_status(diagnostic_device, mocker):
    replies = iter(
        [
            b"[VER:Paw 1.0.0:]\r\nok\r\n",
            b"$/board=MKS-DLC32 V2.1\nok\n",
            b"<Alarm>\n",
            b"$/interlock/arm_pin=NO_PIN\nok\n",
            b"ok\n",
            b"<Idle|MPos:0,0,0|FS:0,0>\n",
        ],
    )
    serial = diagnostic_device(grbl_jog, responder=lambda _: [next(replies)])
    mocker.patch.object(pyserial, "Serial", return_value=serial)
    grbl_protocol.connect("FAKE", grbl_jog.log).close()
    probe = [b"$I\n", b"$/board\n", b"?", b"$/interlock/arm_pin\n"]
    assert serial.writes == [*probe, b"$X\n", b"?"]


@pytest.mark.parametrize(
    "status, gate, error",
    [
        (b"<Alarm>", b"O1", "Alarm"),
        (b"<ConfigAlarm>", b"O1", "ConfigAlarm"),
        (b"<Idle>\n<Alarm>", b"O1", "Alarm"),
        (b"<Idle>\n<Run>", b"O1", "Run"),
        (b"<Run>", b"O1", "Run"),
        (b"rst:0x1\n<Idle>", b"O1", "GRBL reset"),
        (b"ok\n<Idle>", b"O1", "Unexpected GRBL acknowledgment"),
        (b"<Idle>", b"O0", "gate is disabled"),
        (b"<Idle|MPos:0,0,0|FS:0,0>", b"O1", None),
    ],
)
def test_pcw_diagnostics_obey_arm_interlock_and_profile(
    diagnostic_script, diagnostic_device, monkeypatch, mocker, status, gate, error
):
    replies = {
        b"$I\n": b"[VER:Paw 1.0.0:]\r\nok\r\n",
        b"$/board\n": b"$/board=PCW-MC-01 v1.0\nok\n",
        b"?": status + b"\n",
        b"$/interlock/arm_pin\n": b"$/interlock/arm_pin=gpio.27\nok\n",
        b"$GD\n": b"27 GPIO27 " + gate + b"\nok\n",
    }
    serial = diagnostic_device(
        diagnostic_script, responder=lambda cmd: [replies.get(cmd, b"ok\n")]
    )
    mocker.patch.object(pyserial, "Serial", return_value=serial)
    mocker.patch.object(diagnostic_script, "configure_console")
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--port", "FAKE"])
    if error:
        with pytest.raises(RuntimeError, match=error):
            diagnostic_script.main()
        assert set(serial.writes) <= replies.keys()
    else:
        assert diagnostic_script.main() == 0
        assert serial.writes[:5] == list(replies)
        assert not any(
            cmd.startswith((b"$X", b"$$", b"$1=", b"$30=", b"$32=", b"$33="))
            for cmd in serial.writes
        )
        if diagnostic_script is grbl_jog:
            assert b"$13=0\n" in serial.writes
        else:
            assert serial.writes[-1] == b"M5\n"
    assert serial.closed


def test_send_empty_early_read_does_not_discard_later_reply(
    diagnostic_script, diagnostic_device
):
    serial = diagnostic_device(diagnostic_script, [b"", b"ok\n"])

    diagnostic_script.send(serial, "G90")

    assert serial.clock.now == 3
    assert serial.timeout == 3


def test_send_bounds_a_port_without_a_native_timeout(
    diagnostic_script, diagnostic_device
):
    serial = diagnostic_device(diagnostic_script)
    serial.timeout = None

    with pytest.raises(RuntimeError, match="no reply to"):
        diagnostic_script.send(serial, "G90", timeout=0.25)

    assert serial.read_timeouts == [0.25]
    assert serial.timeout is None


def test_query_status_zero_budget_does_not_read(diagnostic_script, diagnostic_device):
    serial = diagnostic_device(diagnostic_script)

    status = grbl_protocol.query_status(serial, timeout=0)

    assert status == ""
    assert serial.read_sizes == []


def test_send_reassembles_reply_and_uses_one_line_ending(
    diagnostic_script, diagnostic_device
):
    serial = diagnostic_device(diagnostic_script, [b"[MSG:ready]\r\n", b"o", b"k\n"])

    diagnostic_script.send(serial, "G90")

    assert serial.writes == [b"G90\n"]
    assert serial.timeout == 3
    assert serial.timeout_updates == []


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (b"error:3\n", "GRBL error"),
        (b"error: 162\n", "GRBL error"),
        (b"error:23\n", "GRBL error"),
        (b"ALARM:1\n", "GRBL alarm"),
    ],
)
def test_send_controller_failure_is_not_swallowed(
    diagnostic_script, diagnostic_device, reply, message
):
    serial = diagnostic_device(diagnostic_script, [reply])

    with pytest.raises(RuntimeError, match=message):
        diagnostic_script.send(serial, "$13=0")


def test_setup_rejects_excessive_query_reply_before_board_selection(
    diagnostic_device, mocker
):
    serial = diagnostic_device(
        grbl_jog, responder=lambda _: [b"[MSG:waiting]\n" * 320 + b"ok\n"]
    )
    mocker.patch.object(pyserial, "Serial", return_value=serial)

    with pytest.raises(RuntimeError, match="query reply exceeds"):
        grbl_protocol.connect("FAKE", grbl_jog.log)

    assert serial.timeout == 3
    assert serial.writes == [b"$I\n"]


@pytest.mark.parametrize("reply", [b"[MSG:waiting]\n" * 100, b"x" * 1000])
def test_regression_send_continuous_bytes_cannot_extend_deadline(
    diagnostic_script, diagnostic_device, reply
):
    serial = diagnostic_device(diagnostic_script, [reply], byte_delay=0.25)

    with pytest.raises(RuntimeError, match="no reply to"):
        diagnostic_script.send(serial, "G90")

    assert serial.clock.now == pytest.approx(12)
    assert set(serial.read_sizes) == {1}
    assert serial.timeout == 3


def test_send_unterminated_reply_has_bounded_size(diagnostic_script, diagnostic_device):
    serial = diagnostic_device(diagnostic_script, [b"x" * 4096])

    with pytest.raises(RuntimeError, match="reply exceeds 4096 bytes"):
        diagnostic_script.send(serial, "G90")

    assert len(serial.read_sizes) == 4096
    assert serial.timeout == 3


def test_send_native_read_uses_remaining_budget(diagnostic_script, diagnostic_device):
    serial = diagnostic_device(diagnostic_script)

    with pytest.raises(RuntimeError, match="no reply to"):
        diagnostic_script.send(serial, "G90", timeout=0.25)

    assert serial.read_timeouts == [0.25]
    assert serial.timeout == 3
    assert serial.timeout_updates == [0.25, 3]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_send_read_failure_restores_port_timeout(
    diagnostic_script, diagnostic_device, mocker, error
):
    serial = diagnostic_device(diagnostic_script)
    mocker.patch.object(serial, "read", side_effect=error("disconnected"))

    with pytest.raises(error, match="disconnected"):
        diagnostic_script.send(serial, "G90", timeout=0.25)

    assert serial.timeout == 3
    assert serial.timeout_updates == [0.25, 3]


def test_send_corrupt_acknowledgment_is_not_accepted(
    diagnostic_script, diagnostic_device
):
    serial = diagnostic_device(diagnostic_script, [b"o\xffk\n", b"ok\n"])

    with pytest.raises(UnicodeDecodeError):
        diagnostic_script.send(serial, "G90", timeout=0.25)

    assert list(serial.replies) == [b"ok\n"]
    assert serial.timeout == 3
    assert serial.timeout_updates == [0.25, 3]


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_send_invalid_timeout_never_writes(
    diagnostic_script, diagnostic_device, timeout
):
    serial = diagnostic_device(diagnostic_script)

    with pytest.raises(ValueError, match="finite and positive"):
        diagnostic_script.send(serial, "G90", timeout=timeout)

    assert serial.writes == []


@pytest.mark.parametrize("reply", [b"<Idle", b"<Idle|WPos:1,2"])
def test_query_status_rejects_incomplete_report(
    diagnostic_script, diagnostic_device, reply
):
    serial = diagnostic_device(diagnostic_script, [reply])

    result = grbl_protocol.query_status(serial)

    assert result == ""
    assert serial.clock.now == pytest.approx(3)
