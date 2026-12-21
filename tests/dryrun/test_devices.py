"""Check the virtual FluidNC serial port and camera controls."""

from contextlib import closing
from io import StringIO

import cv2
import numpy as np
import pytest

from physiclaw.cli.flash import BOARD_NAMES, USB_BOARDS
from physiclaw.core.hardware.arm import StylusArm
from physiclaw.dryrun.devices import CaptureControls, CaptureDevice, SerialDevice


def test_arm_discovers_and_initializes_virtual_fluidnc_without_rejections(mocker):
    mocker.patch("time.sleep")
    transcript = StringIO()
    device = SerialDevice(12 + 34j, mocker.Mock(), transcript)
    (port,) = device.list_ports()
    board = USB_BOARDS[port.vid, port.pid]
    assert board == "pcw-mc-01"
    with closing(StylusArm(backend=device)) as arm:
        arm.setup()
        assert arm.position() == (0.0, 0.0)

    assert device.failure is None
    assert f"$/board={BOARD_NAMES[board]}" in transcript.getvalue()
    assert "error:" not in transcript.getvalue()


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
