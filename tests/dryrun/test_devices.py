"""Check the virtual Paw serial port and camera controls."""

from contextlib import closing
from io import StringIO

import cv2
import numpy as np
import pytest

from physiclaw.common.firmware import BOARD_NAMES, MKS, PCW, USB_BOARDS
from physiclaw.core.hardware.arm import StylusArm
from physiclaw.core.hardware.device import ProtocolError
from physiclaw.dryrun.devices import CaptureControls, CaptureDevice, SerialDevice


def test_unknown_board_cannot_appear_as_a_virtual_mks(mocker):
    with pytest.raises(ValueError, match="Unknown Paw board"):
        SerialDevice(0j, mocker.Mock(), StringIO(), board="unknown")


@pytest.mark.parametrize("board", BOARD_NAMES)
def test_arm_discovers_and_initializes_virtual_paw_without_rejections(mocker, board):
    mocker.patch("time.sleep")
    transcript = StringIO()
    device = SerialDevice(12 + 34j, mocker.Mock(), transcript, board=board)
    (port,) = device.list_ports()
    assert USB_BOARDS[port.vid, port.pid] == board
    with closing(StylusArm(backend=device)) as arm:
        arm.setup()
        assert arm.transport.query("$/stepping/idle_ms") == [
            "$/stepping/idle_ms=600000"
        ]
        assert arm.position() == (0.0, 0.0)
        arm.jog(2, -3)
        assert arm.position() == (2.0, -3.0)

    assert device.failure is None
    assert "[VER:Paw 1.0.0:]" in transcript.getvalue()
    assert ("$GD" in transcript.getvalue()) == (board == PCW)
    assert f"$/board={BOARD_NAMES[board]}" in transcript.getvalue()
    assert "error:" not in transcript.getvalue()


def test_virtual_mks_has_no_gate(mocker):
    mocker.patch("time.sleep")
    device = SerialDevice(0j, mocker.Mock(), StringIO(), board=MKS)
    with closing(StylusArm(backend=device)) as arm:
        assert arm.transport.query("$/interlock/arm_pin") == [
            "$/interlock/arm_pin=NO_PIN"
        ]
        with pytest.raises(ProtocolError, match="error:3"):
            arm.transport.query("$GD")
        arm.setup()
    assert device.failure is None


def test_virtual_arm_reports_contact_even_when_motion_is_idle(mocker):
    mocker.patch("time.sleep")
    device = SerialDevice(0j, mocker.Mock(), StringIO())
    with closing(StylusArm(backend=device)) as arm:
        arm.transport.send("M3 S750")
        assert arm.transport.query_status() == "<Idle|WPos:0.000,0.000,0.000|FS:0,750>"
        arm.setup()
        assert arm.transport.query_status() == "<Idle|WPos:0.000,0.000,0.000|FS:0,0>"


def test_zero_duty_releases_contact_once(mocker):
    mocker.patch("time.sleep")
    touch = mocker.Mock()
    device = SerialDevice(0j, touch, StringIO())
    with closing(StylusArm(backend=device)) as arm:
        arm.transport.send("M3 S1000")
        arm.transport.send("G4 P0.08")
        arm.transport.send("M3 S0")
        assert "|FS:0,0" in arm.transport.query_status()
        touch.assert_called_once_with(0j, 0j, 0.08)
        arm.transport.send("M5")
    touch.assert_called_once()


@pytest.mark.parametrize("board", BOARD_NAMES)
def test_invalid_duty_disarms_only_during_contact(mocker, board):
    mocker.patch("time.sleep")
    device = SerialDevice(0j, mocker.Mock(), StringIO(), board=board)
    with closing(StylusArm(backend=device)) as arm:
        wire = arm.transport
        with pytest.raises(ProtocolError, match="error:4"):
            wire.send("M3 S-1")
        wire.send("M3 S750")
        with pytest.raises(ProtocolError, match="error:38"):
            wire.send("M3 S1001")
        assert wire.query_status(startup=True).startswith("<Alarm|")
        if board == PCW:
            assert wire.query("$GD") == ["27 GPIO27 O0"]
        wire.send("M5")
        with pytest.raises(ProtocolError, match="error:9"):
            wire.send("M3 S750")
        arm.unlock()
        assert "|FS:0,0" in wire.query_status()


@pytest.mark.parametrize("value", [True, -1, 137.5, float("nan"), float("inf"), 2**31])
def test_invalid_focus_preserves_autofocus_and_position(value: float) -> None:
    camera = CaptureDevice(lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    controls = CaptureControls()
    camera.set(cv2.CAP_PROP_FOCUS, 42)
    controls.camera_unlock_focus(camera)

    assert not controls.camera_apply_focus(camera, value)
    assert camera.get(cv2.CAP_PROP_AUTOFOCUS) == 1
    assert controls.camera_read_focus(camera) == 42


@pytest.mark.parametrize("value", [0, 137.0, 2**31 - 1])
def test_valid_focus_position_disables_autofocus(value: float) -> None:
    camera = CaptureDevice(lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    controls = CaptureControls()
    controls.camera_unlock_focus(camera)

    assert controls.camera_apply_focus(camera, value)
    assert camera.get(cv2.CAP_PROP_AUTOFOCUS) == 0
    assert controls.camera_read_focus(camera) == value
