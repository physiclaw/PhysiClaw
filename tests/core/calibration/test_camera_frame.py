"""Camera orientation, marker retries, and placement diagnostics."""

from __future__ import annotations

from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from physiclaw.core.bridge import CalibrationState
from physiclaw.core.calibration import camera_frame as camera_frame_mod
from physiclaw.core.calibration.camera_frame import (
    _pick_rotation_from_markers,
    calibrate_camera_frame,
)


def test_calibrate_camera_frame_raises_when_camera_dead() -> None:
    cam = MagicMock()
    cam.raw_frame.return_value = None
    cal = MagicMock()

    with pytest.raises(RuntimeError, match="Camera read failed"):
        calibrate_camera_frame(cam, cal)


@pytest.mark.parametrize("setup_ok", [True, False])
def test_calibrate_camera_frame_returns_diagnostic_dict(
    mocker, caplog, setup_ok
) -> None:
    import logging

    from physiclaw.common.log_style import ConsoleFilter, TaggedFormatter

    cam = MagicMock()
    cam.raw_frame.return_value = np.zeros((480, 640, 3), np.uint8)
    cal = MagicMock()
    issues = [] if setup_ok else ["Phone tilted"]
    mocker.patch.object(
        camera_frame_mod,
        "check_phone_in_frame",
        return_value={
            "ok": setup_ok,
            "issues": issues,
            "coverage": 0.9,
            "aspect_ratio": 16 / 9,
            "image_size": (480, 640),
            "phone_region": (0, 0, 100, 100),
        },
    )
    mocker.patch.object(
        camera_frame_mod,
        "_pick_rotation_from_markers",
        return_value=(cv2.ROTATE_90_CLOCKWISE, "90° clockwise"),
    )

    with caplog.at_level(logging.INFO):
        out = calibrate_camera_frame(cam, cal)

    assert out["rotation"] == cv2.ROTATE_90_CLOCKWISE
    assert out["rotation_name"] == "90° clockwise"
    assert out["setup_ok"] is setup_ok
    assert out["issues"] == issues
    assert out["coverage"] == 0.9
    cal.set_phase.assert_called_once_with("markers")
    cam.raw_frame.assert_called_once()
    console_filter = ConsoleFilter(verbose=False)
    formatter = TaggedFormatter("physiclaw", False, verbose=False)
    lines = [
        formatter.format(record)
        for record in caplog.records
        if console_filter.filter(record)
    ]
    assert len(lines) == (2 if setup_ok else 1)
    assert "checking camera alignment" in lines[0]
    if setup_ok:
        assert "Camera alignment ready" in lines[1]
    assert all(record.levelno < logging.WARNING for record in caplog.records)
    assert f"setup_ok={setup_ok}" in caplog.text


def _draw_marker(
    frame: np.ndarray, cx: int, cy: int, color_bgr: tuple[int, int, int], size: int = 30
) -> None:
    """Draw a saturated swatch at (cx, cy). Size 30 → area 900 ≥ min_area=500."""
    s = size // 2
    frame[cy - s : cy + s, cx - s : cx + s] = color_bgr


def _frame_with_up_and_right(
    up_xy: tuple[int, int], right_xy: tuple[int, int], shape=(600, 800, 3)
) -> np.ndarray:
    img = np.zeros(shape, dtype=np.uint8)
    _draw_marker(img, *up_xy, color_bgr=(255, 100, 0))  # blue (BGR)
    _draw_marker(img, *right_xy, color_bgr=(0, 50, 255))  # red (BGR)
    return img


def test_camera_frame_waits_for_both_markers_in_one_frame():
    both = _frame_with_up_and_right((400, 100), (500, 300))
    cam = MagicMock()
    cam.raw_frame.side_effect = [np.zeros_like(both), both[:200], both[200:], both]

    frame, rotation, _ = camera_frame_mod._wait_for_markers(cam, None)

    assert frame is both
    assert rotation == -1
    assert cam.raw_frame.call_count == 4


def test_marker_retries_share_five_second_deadline(mocker):
    clock = mocker.patch.object(camera_frame_mod, "time")
    clock.monotonic.return_value = 0
    cam = MagicMock()

    def read(*, next_timeout):
        clock.monotonic.return_value += min(2, next_timeout)
        return np.zeros((100, 100, 3), np.uint8) if next_timeout >= 2 else None

    cam.raw_frame.side_effect = read
    with pytest.raises(RuntimeError, match="UP .*marker not found.*5s"):
        calibrate_camera_frame(cam, CalibrationState())

    assert [c.kwargs["next_timeout"] for c in cam.raw_frame.call_args_list] == [5, 3, 1]


def test_marker_pair_detected_after_deadline_is_rejected(mocker):
    clock = mocker.patch.object(camera_frame_mod, "time")
    clock.monotonic.return_value = 0

    def detect(frame, viewport):
        clock.monotonic.return_value = 5
        return -1, "0°"

    mocker.patch.object(camera_frame_mod, "_pick_rotation_from_markers", detect)
    with pytest.raises(RuntimeError, match="timed out after 5s"):
        calibrate_camera_frame(MagicMock(), CalibrationState())


@pytest.mark.parametrize(
    "up,right,rotation,label",
    [
        ((50, 100), (50, 200), -1, "0° — no rotation needed"),
        ((400, 100), (500, 300), -1, "0° — no rotation needed"),
        ((100, 50), (200, 50), cv2.ROTATE_90_CLOCKWISE, "90° clockwise"),
        ((100, 300), (300, 320), cv2.ROTATE_90_CLOCKWISE, "90° clockwise"),
        ((50, 200), (50, 100), cv2.ROTATE_180, "180°"),
        ((400, 500), (300, 100), cv2.ROTATE_180, "180°"),
        ((200, 50), (100, 50), cv2.ROTATE_90_COUNTERCLOCKWISE, "90° counter-clockwise"),
        (
            (700, 300),
            (300, 290),
            cv2.ROTATE_90_COUNTERCLOCKWISE,
            "90° counter-clockwise",
        ),
    ],
)
def test_marker_rotation(up, right, rotation, label):
    assert _pick_rotation_from_markers(_frame_with_up_and_right(up, right)) == (
        rotation,
        label,
    )


@pytest.mark.parametrize(
    "color,missing",
    [
        (None, r"UP \(blue\)"),
        ((0, 50, 255), r"UP \(blue\)"),
        ((255, 100, 0), r"RIGHT \(red\)"),
    ],
)
def test_missing_marker(color, missing):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    if color is not None:
        _draw_marker(frame, 50, 50, color)
    with pytest.raises(RuntimeError, match=rf"^{missing} marker not found$"):
        _pick_rotation_from_markers(frame)


def test_pick_rotation_detects_red_at_high_hue_end() -> None:
    b, g, r = cv2.cvtColor(
        np.array([[[175, 200, 200]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
    )[0, 0]
    red_hi = (int(b), int(g), int(r))
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    _draw_marker(img, 400, 100, (255, 100, 0))  # blue UP
    _draw_marker(img, 500, 300, red_hi)  # red RIGHT, high-hue end

    code, label = _pick_rotation_from_markers(img)

    assert code == -1
    assert label == "0° — no rotation needed"


@pytest.mark.parametrize(
    ("capture_rotation", "expected"),
    [
        (-1, -1),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE),
        (cv2.ROTATE_180, cv2.ROTATE_180),
        (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ],
)
def test_camera_frame_finds_quarter_turn_for_rolled_phone(capture_rotation, expected):
    cal = CalibrationState()
    cal.screen_dimension = {"viewport_width": 390, "viewport_height": 700}
    cal.set_phase("markers")
    markers = cal.get_state()["markers"]
    angle = np.radians(-26)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )

    def camera_point(viewport_pct):
        offset = (np.array(viewport_pct) - 0.5) * (390, 700)
        return tuple(np.rint(rotation @ offset + 450).astype(int))

    assert isinstance(markers, dict)
    frame = _frame_with_up_and_right(
        camera_point(markers["up"]), camera_point(markers["right"]), shape=(900, 900, 3)
    )
    cam = MagicMock()
    cam.raw_frame.return_value = (
        cv2.rotate(frame, capture_rotation) if capture_rotation >= 0 else frame
    )
    assert calibrate_camera_frame(cam, cal)["rotation"] == expected
