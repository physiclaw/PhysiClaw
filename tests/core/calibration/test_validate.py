"""Tests for `physiclaw.core.calibration.validate` — full-chain checks.

`validate_calibration` runs with simple mappings and a mocked
`_detect_orange_dot`, exercising the pass path, the undetected-dot and
off-screen-back-projection fallbacks (which must degrade to the known
position, never steer the arm off the panel), the tap-retry cycle, and
the no-touch failure record. `trace_screen_edge` is pinned to its 9
edge visits.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from physiclaw.core.bridge import CalibrationState
from physiclaw.core.calibration import validate as validate_mod
from physiclaw.core.calibration._common import PreconditionError
from physiclaw.core.geometry import ViewportShift
from tests.core.calibration.conftest import make_cal as _make_cal


def _identity_pct_to_grbl() -> np.ndarray:
    return np.array(
        [
            [10.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
        ]
    )


# ---------- validate_calibration ----------


@pytest.mark.parametrize(
    "viewport_size",
    [(844, 390), (390, 1200)],
)
def test_stale_viewport_cannot_generate_offscreen_validation_motion(
    mocker, viewport_size
):
    cal = CalibrationState()
    cal.viewport_shift = ViewportShift(0, 0, 3, 1170, 2532)
    w, h = viewport_size
    cal.screen_dimension = {"viewport_width": w, "viewport_height": h}
    mocker.patch.object(validate_mod.random, "random", return_value=0.9)
    arm, camera = MagicMock(), MagicMock()

    with pytest.raises(PreconditionError, match="remeasure the viewport"):
        validate_mod.validate_calibration(
            arm,
            camera,
            cal,
            -1,
            _identity_pct_to_grbl(),
            np.eye(3),
            num_tests=1,
        )

    arm.rapid_to.assert_not_called()
    arm.tap.assert_not_called()
    camera.raw_frame.assert_not_called()
    assert cal.phase == "idle"


@pytest.mark.parametrize(
    "count,hits,level",
    [
        (5, 2, logging.WARNING),
        (5, 3, logging.INFO),
        (5, 4, logging.INFO),
        (2, 1, logging.WARNING),
        (2, 2, logging.INFO),
    ],
)
def test_validation_log_matches_setup_and_warm_start_verdicts(
    mocker, caplog, count, hits, level
):
    mocker.patch.object(
        validate_mod,
        "_run_validation_test",
        side_effect=[{"passed": i < hits} for i in range(count)],
    )
    with caplog.at_level(logging.INFO, logger=validate_mod.__name__):
        validate_mod.validate_calibration(
            MagicMock(),
            MagicMock(),
            _make_cal(),
            -1,
            _identity_pct_to_grbl(),
            np.eye(3),
            num_tests=count,
        )
    (summary,) = (
        r for r in caplog.records if getattr(r, "event", "") == "calibration.checked"
    )
    assert summary.levelno == level
    assert f"{hits}/{count}" in summary.getMessage()
    verdict = "passed" if level == logging.INFO else "failed"
    assert summary.console_message == f"Calibration check {verdict}."


def test_validate_calibration_records_passed_when_touches_match(mocker) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm = MagicMock()
    cam = MagicMock()
    cam.raw_frame.return_value = np.zeros((100, 100, 3), np.uint8)
    cal = _make_cal()

    # detect_orange_dot returns the dot at the same pct (camera 0-1 = screen 0-1).
    mocker.patch.object(
        validate_mod,
        "_detect_orange_dot",
        side_effect=lambda f, **kw: (50, 50),  # at center of 100×100 → 0.5 pct
    )
    # Touches always come back at the expected position.
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]] * 5

    results = validate_mod.validate_calibration(
        arm,
        cam,
        cal,
        rotation=-1,
        pct_to_grbl=_identity_pct_to_grbl(),
        pct_to_cam=np.eye(3),
        cam_size=(100, 100),
        num_tests=2,
    )

    assert len(results) == 2
    assert all(r["passed"] for r in results)


def test_validate_calibration_falls_back_when_dot_undetected(mocker) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm = MagicMock()
    cam = MagicMock()
    cam.raw_frame.return_value = np.zeros((100, 100, 3), np.uint8)
    cal = _make_cal()
    mocker.patch.object(validate_mod, "_detect_orange_dot", return_value=None)
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]] * 1

    results = validate_mod.validate_calibration(
        arm,
        cam,
        cal,
        rotation=-1,
        pct_to_grbl=_identity_pct_to_grbl(),
        pct_to_cam=np.eye(3),
        cam_size=(100, 100),
        num_tests=1,
    )

    assert len(results) == 1
    assert results[0]["passed"] is False
    assert results[0]["camera_observed"] is False
    assert results[0]["error"] == 0
    arm.rapid_to.assert_called_with(5.0, 10.0)


def test_validate_uses_live_rotated_camera_resolution(mocker) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm, cam, cal = MagicMock(), MagicMock(), _make_cal()
    frame = np.zeros((400, 200, 3), np.uint8)
    cv2.circle(frame, (100, 200), 10, (0, 128, 255), -1)
    cam.raw_frame.return_value = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]]

    results = validate_mod.validate_calibration(
        arm,
        cam,
        cal,
        cv2.ROTATE_90_CLOCKWISE,
        _identity_pct_to_grbl(),
        np.eye(3),
        cam_size=(100, 200),
        num_tests=1,
    )

    assert results[0]["passed"]
    arm.rapid_to.assert_called_with(5.0, 10.0)


def test_validate_rejects_changed_camera_aspect_before_tapping(mocker) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    arm, cam, cal = MagicMock(), MagicMock(), _make_cal()
    cam.raw_frame.return_value = np.zeros((100, 200, 3), np.uint8)

    with pytest.raises(ValueError, match="Camera aspect changed"):
        validate_mod.validate_calibration(
            arm,
            cam,
            cal,
            -1,
            _identity_pct_to_grbl(),
            np.eye(3),
            cam_size=(100, 100),
            num_tests=1,
        )

    arm.tap.assert_not_called()


def test_validate_calibration_records_failure_on_no_touch(mocker, caplog) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm = MagicMock()
    cam = MagicMock()
    cam.raw_frame.return_value = np.zeros((100, 100, 3), np.uint8)
    cal = _make_cal()
    mocker.patch.object(
        validate_mod,
        "_detect_orange_dot",
        return_value=(50, 50),
    )
    # All flushes return empty → tap retries 4 times, each fails.
    cal.flush_touches.return_value = []

    results = validate_mod.validate_calibration(
        arm,
        cam,
        cal,
        rotation=-1,
        pct_to_grbl=_identity_pct_to_grbl(),
        pct_to_cam=np.eye(3),
        cam_size=(100, 100),
        num_tests=1,
    )

    assert len(results) == 1
    assert results[0]["passed"] is False
    assert results[0]["error"] == 999.0
    record = next(
        r for r in caplog.records if getattr(r, "event", "") == "calibration.checked"
    )
    assert record.levelno == logging.WARNING
    assert record.console_message == "Calibration check failed."


def test_validate_calibration_refires_on_miss(mocker) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm = MagicMock()
    cam = MagicMock()
    cam.raw_frame.return_value = np.zeros((100, 100, 3), np.uint8)
    cal = _make_cal()
    mocker.patch.object(validate_mod, "_detect_orange_dot", return_value=(50, 50))

    # First two flushes (clear + miss) then clear + hit on retry.
    cal.flush_touches.side_effect = [
        [],
        [],  # attempt 0: clear + miss
        [],
        [{"x": 0.5, "y": 0.5}],  # attempt 1: clear + hit
    ]

    results = validate_mod.validate_calibration(
        arm,
        cam,
        cal,
        rotation=-1,
        pct_to_grbl=_identity_pct_to_grbl(),
        pct_to_cam=np.eye(3),
        cam_size=(100, 100),
        num_tests=1,
    )

    assert results[0]["passed"] is True


@pytest.mark.parametrize("detected", [(200, 200), (-2, 50)])
def test_validate_calibration_rejects_off_screen_backprojection(
    mocker, caplog, detected
) -> None:
    # A detected blob that back-projects past the panel edge must not steer the
    # arm off-screen — the guard falls back to the known position instead.
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm = MagicMock()
    cam = MagicMock()
    cam.raw_frame.return_value = np.zeros((100, 100, 3), np.uint8)
    cal = _make_cal()
    # (200, 200) on a 100×100 frame → camera 0-1 (2, 2) → back-projects off-screen.
    mocker.patch.object(validate_mod, "_detect_orange_dot", return_value=detected)
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]]

    with caplog.at_level("WARNING"):
        results = validate_mod.validate_calibration(
            arm,
            cam,
            cal,
            rotation=-1,
            pct_to_grbl=_identity_pct_to_grbl(),
            pct_to_cam=np.eye(3),
            cam_size=(100, 100),
            num_tests=1,
        )

    assert results[0]["passed"] is False
    assert results[0]["camera_observed"] is False
    assert results[0]["error"] == 0
    arm.rapid_to.assert_called_with(5.0, 10.0)
    assert any("off-screen" in r.message for r in caplog.records)


# ---------- trace_screen_edge ----------


def test_trace_screen_edge_visits_all_check_points(mocker) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    arm = MagicMock()
    transforms = MagicMock()
    transforms.pct_to_grbl_mm.side_effect = lambda x, y: (x * 100, y * 100)

    validate_mod.trace_screen_edge(arm, transforms)

    # 9 check points + 2 return_to_origin → 9 fast moves + 2 origin returns.
    assert arm.rapid_to.call_count == 9
    assert arm.return_to_origin.call_count == 2


def test_regression_validation_without_camera_cannot_pass_on_accurate_touches(
    mocker,
) -> None:
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    cam, arm, cal = MagicMock(), MagicMock(), _make_cal()
    cam.raw_frame.return_value = None
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]] * 2

    results = validate_mod.validate_calibration(
        arm,
        cam,
        cal,
        -1,
        _identity_pct_to_grbl(),
        np.eye(3),
        cam_size=(100, 100),
        num_tests=2,
    )

    assert [r["passed"] for r in results] == [False, False]
    assert [r["camera_observed"] for r in results] == [False, False]
    assert [r["error"] for r in results] == [0, 0]
    arm.rapid_to.assert_called_with(5.0, 10.0)


@pytest.mark.parametrize("which", ["arm", "camera"])
def test_validation_rejects_degenerate_mapping_before_motion(mocker, which) -> None:
    arm, cam, cal = MagicMock(), MagicMock(), _make_cal()
    matrices = {"arm": _identity_pct_to_grbl(), "camera": np.eye(3)}
    matrices[which] = np.zeros_like(matrices[which])

    with pytest.raises(ValueError, match="invertible"):
        validate_mod.validate_calibration(
            arm, cam, cal, -1, matrices["arm"], matrices["camera"]
        )

    arm.rapid_to.assert_not_called()
    cal.set_phase.assert_not_called()


def test_projective_validation_uses_real_backprojection_and_unchanged_arm(mocker):
    mocker.patch.object(validate_mod.time, "sleep")
    camera = MagicMock()
    camera.raw_frame.return_value = np.zeros((1200, 800, 3), np.uint8)
    cal = _make_cal()
    matrix = np.array([[0.6, 0.02, 0.1], [-0.01, 0.72, 0.1], [-0.02, 0.035, 1.0]])
    targets = validate_mod.SETUP_TARGETS
    assert len(targets) == 5
    dots = []
    for x, y in targets:
        u, v, d = matrix @ [x, y, 1]
        dots.append((800 * u / d, 1200 * v / d))
    detect = mocker.patch.object(validate_mod, "_detect_orange_dot", side_effect=dots)
    tap = mocker.patch.object(
        validate_mod,
        "_tap_and_read",
        side_effect=[{"x": x, "y": y} for x, y in targets],
    )
    results = validate_mod.validate_calibration(
        MagicMock(), camera, cal, -1, _identity_pct_to_grbl(), matrix, (800, 1200)
    )
    assert all(r["passed"] for r in results)
    for (x, y), pixel, matched, landed in zip(
        targets, dots, detect.call_args_list, tap.call_args_list, strict=True
    ):
        assert matched.kwargs["near"] == pytest.approx(pixel)
        assert landed.args[2:] == pytest.approx((10 * x, 20 * y))


def test_reflection_on_inverse_horizon_fails_only_that_target(mocker):
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm, cam, cal = MagicMock(), MagicMock(), _make_cal()
    # The center maps to (50, 100). A reflection at (100, 100) is within
    # the 60 px search radius but has zero inverse projective depth.
    mapping = np.array([[0.5, 0, 0], [0, 1, 0], [2, 0, 1]])
    frames = [np.zeros((400, 400, 3), np.uint8) for _ in range(2)]
    for frame, x in zip(frames, (100, 50), strict=True):
        cv2.circle(frame, (x, 100), 10, (0, 128, 255), -1)
    cam.raw_frame.side_effect = frames
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]] * 2
    results = validate_mod.validate_calibration(
        arm, cam, cal, -1, _identity_pct_to_grbl(), mapping, (400, 400), num_tests=2
    )
    assert [r["passed"] for r in results] == [False, True]
    assert not results[0]["camera_observed"]
    assert results[0]["camera_pct"] == (0.5, 0.5)


def test_in_panel_reflection_cannot_steer_or_certify_probe(mocker):
    mocker.patch.object(validate_mod.time, "sleep")
    mocker.patch.object(validate_mod.random, "random", return_value=0.5)
    arm, cam, cal = MagicMock(), MagicMock(), _make_cal()
    events = mocker.patch.object(validate_mod, "record_event")
    # The only orange blob is within the camera search radius but 10% of
    # the screen away from the requested dot. A good fallback tap must fail.
    frame = np.zeros((400, 400, 3), np.uint8)
    cv2.circle(frame, (240, 200), 10, (0, 128, 255), -1)
    cam.raw_frame.return_value = frame
    cal.flush_touches.side_effect = [[], [{"x": 0.5, "y": 0.5}]]
    (result,) = validate_mod.validate_calibration(
        arm, cam, cal, -1, _identity_pct_to_grbl(), np.eye(3), (400, 400), num_tests=1
    )
    arm.rapid_to.assert_called_with(5.0, 10.0)
    assert result["error"] == 0
    assert not result["camera_observed"] and not result["passed"]
    (observation,) = (
        c for c in events.call_args_list if c.args[0] == "validation.camera_observation"
    )
    assert observation.kwargs["fallback"] is True
