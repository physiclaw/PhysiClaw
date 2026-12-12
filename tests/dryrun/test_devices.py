"""Check how the virtual camera handles valid and invalid focus positions."""

import cv2
import numpy as np
import pytest

from physiclaw.dryrun.devices import CaptureControls, CaptureDevice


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
