"""Tests for `physiclaw.core.hardware.grbl` — serial-port GRBL detection.

`serial.tools.list_ports.comports()` and `serial.Serial` are mocked
so tests don't touch real hardware.
"""

from __future__ import annotations

import errno
import time
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import serial

from physiclaw.core.hardware.grbl import (
    GRBL_BAUDRATE,
    FirmwareMismatch,
    candidate_ports,
    detect_grbl,
)


def _port_info(
    device: str, description: str = "", vid: int | None = 0x9999
) -> SimpleNamespace:
    # vid defaults to a generic USB vid (NOT a known serial-bridge VID), so
    # priority is driven by the name keyword unless a test sets vid explicitly.
    # Use vid=None for a built-in/virtual UART (e.g. /dev/ttyS0), or 0x1A86
    # (CH340) to model a real GRBL board's bridge chip by VID alone.
    return SimpleNamespace(device=device, description=description, vid=vid)


# ---------- constants ----------


def test_grbl_baudrate_is_115200() -> None:
    assert GRBL_BAUDRATE == 115200


def test_candidate_ports_filters_out_skip_keywords(mocker) -> None:
    fake_ports = [
        _port_info("/dev/cu.Bluetooth-Incoming", "Bluetooth"),
        _port_info("/dev/cu.usbserial-CH340", "CH340 USB Serial"),
        _port_info("/dev/cu.AirPods-WirelessiAP", "AirPods"),
    ]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    out = candidate_ports()

    assert "/dev/cu.usbserial-CH340" in out
    assert "/dev/cu.Bluetooth-Incoming" not in out
    assert "/dev/cu.AirPods-WirelessiAP" not in out


def test_candidate_ports_prioritizes_known_usb_serial_vid(mocker) -> None:
    # A CH340 (VID 0x1A86) is "likely" even when its name carries no keyword —
    # names vary by OS/driver, the VID is the same everywhere.
    fake_ports = [
        _port_info("/dev/cu.someUSBthing", "", vid=0x9999),  # generic USB device
        _port_info("/dev/cu.blankname", "", vid=0x1A86),  # CH340, by VID only
    ]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    assert candidate_ports()[0] == "/dev/cu.blankname"


def test_candidate_ports_excludes_builtin_uart_without_vid(mocker) -> None:
    # Linux's built-in /dev/ttyS0 (no USB vid) is never the GRBL board.
    fake_ports = [
        _port_info("/dev/ttyS0", "", vid=None),
        _port_info("/dev/ttyUSB0", "USB Serial"),
    ]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    assert candidate_ports() == ["/dev/ttyUSB0"]


def test_candidate_ports_empty_when_only_builtin_uart(mocker) -> None:
    # Board not connected → only /dev/ttyS0 present → report nothing, so flash
    # says "No board found" instead of auto-picking the phantom port.
    fake_ports = [_port_info("/dev/ttyS0", "", vid=None)]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    assert candidate_ports() == []


def test_candidate_ports_sorts_likely_first(mocker) -> None:
    fake_ports = [
        _port_info("/dev/cu.unknown1", "Unknown"),
        _port_info("/dev/cu.usbserial-CP210", "CP2102 USB UART"),
        _port_info("/dev/cu.unknown2", "Random"),
    ]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    out = candidate_ports()

    # CP210 (likely) sorts before unknowns.
    assert out[0] == "/dev/cu.usbserial-CP210"


def test_candidate_ports_returns_empty_when_no_serial_devices(mocker) -> None:
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=[])

    assert candidate_ports() == []


def test_detect_grbl_returns_none_when_no_candidates(mocker) -> None:
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=[])

    assert detect_grbl() is None


_PAW_REPLY = b"[VER:Paw 1.0.0:]\r\nok\r\n"


def _probe_reply(reply: bytes = _PAW_REPLY) -> MagicMock:
    port = MagicMock(in_waiting=0, timeout=2.0)
    port.read.side_effect = BytesIO(reply).read
    return port


@pytest.mark.parametrize(
    "reply",
    [
        _PAW_REPLY,
        b"  [VER:Paw 1.0.0:]  \n ok \n",
        b"[VER:Paw 1.2.3-rc.1+build.2:]\r\nok\r\n",
    ],
)
def test_detect_grbl_returns_port_on_successful_probe(mocker, reply) -> None:
    fake_ports = [_port_info("/dev/cu.usbserial-X", "CH340")]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    fake_serial = _probe_reply(reply)
    open_port = mocker.patch.object(serial, "Serial", return_value=fake_serial)
    mocker.patch.object(time, "sleep")

    out = detect_grbl()

    assert out == "/dev/cu.usbserial-X"
    fake_serial.write.assert_called_once_with(b"$I\n")
    fake_serial.close.assert_called_once_with()
    assert open_port.call_args.kwargs["write_timeout"] == 2


@pytest.mark.parametrize(
    "reply",
    [
        b"random output",
        b"Grbl 1.1h ['$' for help]\r\n",
        b"[VER:1.1h.20190825:]\r\n[OPT:V,15,128]\r\nok\r\n",
        b"[VER:1.1h:Paw 1.0.0]\r\nok\r\n",
        b"[VER:NotPaw 1.0.0:]\r\nok\r\n",
        b"[VER:Other 1.0.0:]\r\nok\r\n",
        b"[VER:Paw unknown:]\r\nok\r\n",
        b"[VER:Paw 1.0:]\r\nok\r\n",
        b"[VER:Paw 01.0.0:]\r\nok\r\n",
        b"[VER:Paw 1.0.0-rc..1:]\r\nok\r\n",
        b"[VER:Paw 1.0.0 clone:]\r\nok\r\n",
        b"[VER:Paw 1.0.0:clone]\r\nok\r\n",
        b"[VER:Paw 1.0.0]\r\nok\r\n",
        b"[VER:Paw 1.0.0:]\n[VER:1.1h:]\nok\n",
        b"[VER:Paw 1.0.0:][VER:1.1h:]\nok\n",
        b"[VER:Pa\xffw 1.0.0:]\nok\n",
        b"[VER:Paw 1.0.0:]\n",
        b"[VER:Paw 1.0.0:]\nerror:23\n",
    ],
)
def test_detect_grbl_skips_unsupported_or_ambiguous_reply(mocker, reply) -> None:
    fake_ports = [
        _port_info("/dev/cu.fake", "FTDI"),
        _port_info("/dev/cu.real", "CH340"),
    ]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    first, second = _probe_reply(reply), _probe_reply()
    mocker.patch.object(serial, "Serial", side_effect=[first, second])
    mocker.patch.object(time, "sleep")

    out = detect_grbl(raise_on_unsupported=True)

    assert out == "/dev/cu.real"
    first.close.assert_called_once_with()
    second.close.assert_called_once_with()


def test_detect_grbl_continues_after_serial_exception_on_a_port(mocker) -> None:
    fake_ports = [
        _port_info("/dev/cu.dead", "FTDI"),
        _port_info("/dev/cu.live", "CH340"),
    ]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    mocker.patch.object(
        serial,
        "Serial",
        side_effect=[serial.SerialException("port busy"), _probe_reply()],
    )
    mocker.patch.object(time, "sleep")

    out = detect_grbl()

    assert out == "/dev/cu.live"


def test_detect_grbl_returns_none_when_all_probes_fail(mocker) -> None:
    fake_ports = [_port_info("/dev/cu.x", "CH340")]
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=fake_ports)

    mocker.patch.object(serial, "Serial", return_value=_probe_reply(b"random response"))
    mocker.patch.object(time, "sleep")

    assert detect_grbl() is None


@pytest.mark.parametrize("strict", [False, True])
def test_unsupported_identity_is_distinct_from_silence(mocker, strict) -> None:
    port = _port_info("/dev/cu.controller", "CP2102N", 0x10C4)
    port.pid = 0xEA60
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=[port])
    peer = _probe_reply(
        b"[VER:4.1 Other v4.1.1 (esp32) :]\r\n[OPT:PHS]\r\n"
        b"[CLUSTER:16]\r\n[MSG:Machine: PhysiClaw]\r\nok\r\n"
    )
    mocker.patch.object(serial, "Serial", return_value=peer)
    mocker.patch.object(time, "sleep")

    if strict:
        with pytest.raises(FirmwareMismatch, match="/dev/cu.controller.*Paw"):
            detect_grbl(raise_on_unsupported=True)
    else:
        assert detect_grbl() is None
    peer.write.assert_called_once_with(b"$I\n")
    peer.close.assert_called_once_with()


@pytest.mark.parametrize(
    "reply",
    [
        b"noise\r\nok\r\n",
        b"[VER:1.1h:]\n",
        b"[MSG:booting]\n" + _PAW_REPLY,
        b"[VER:1.1h:]\n" + _PAW_REPLY,
        b"[VER:1.1h:][VER:2.0:]\nok\n",
    ],
)
def test_ambiguous_identity_cannot_prompt_a_firmware_install(mocker, reply):
    port = _port_info("/dev/cu.controller")
    mocker.patch.object(serial.tools.list_ports, "comports", return_value=[port])
    peer = _probe_reply(reply)
    mocker.patch.object(serial, "Serial", return_value=peer)
    mocker.patch.object(time, "sleep")

    assert detect_grbl(raise_on_unsupported=True) is None
    peer.write.assert_called_once_with(b"$I\n")


@pytest.mark.parametrize("answer", [_PAW_REPLY, b""])
def test_silent_controller_gets_one_fresh_probe_after_usb_renumbering(mocker, answer):
    first = _port_info("/dev/cu.old", "CP2102N", 0x10C4)
    second = _port_info("/dev/cu.new", "CP2102N", 0x10C4)
    for port in (first, second):
        port.pid = 0xEA60
        port.serial_number = "board"
    scan = mocker.patch.object(
        serial.tools.list_ports, "comports", side_effect=[[first], [second]]
    )
    old, new = _probe_reply(b""), _probe_reply(answer)
    open_port = mocker.patch.object(serial, "Serial", side_effect=[old, new])
    mocker.patch.object(time, "sleep")

    assert detect_grbl(raise_on_unsupported=True) == (second.device if answer else None)
    assert scan.call_count == 2
    assert [c.args[0] for c in open_port.call_args_list] == [
        first.device,
        second.device,
    ]
    for peer in (old, new):
        peer.write.assert_called_once_with(b"$I\n")
        peer.close.assert_called_once_with()


def test_disappearing_port_does_not_trigger_a_probe_of_a_different_adapter(mocker):
    first = _port_info("/dev/cu.old", "CH340", 0x1A86)
    other = _port_info("/dev/cu.new", "CH340", 0x1A86)
    first.pid = other.pid = 0x7523
    first.serial_number, other.serial_number = "A", "B"
    scan = mocker.patch.object(
        serial.tools.list_ports, "comports", side_effect=[[first], [other]]
    )
    open_port = mocker.patch.object(
        serial, "Serial", side_effect=FileNotFoundError(errno.ENOENT, "disconnected")
    )
    mocker.patch.object(time, "sleep")

    assert detect_grbl(raise_on_unsupported=True) is None
    assert scan.call_count == 2
    open_port.assert_called_once()
