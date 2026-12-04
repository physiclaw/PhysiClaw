"""Tests for `physiclaw.core.calibration.camera_map` — Mapping B.

`compute_camera_mapping` is driven with synthetic frames: red dots
rendered at the canonical grid positions (optionally pre-rotated, with
off-screen strays, or with a displaced dot) exercise the happy path,
the rotation application, the RGBM corner fence, and both fit-gate
failure modes — the real detection and fitting code runs throughout.
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock

import cv2
import numpy as np
import pytest

from physiclaw.core.bridge.calib import CalibrationState
from physiclaw.core.calibration import camera_map as camera_map_mod
from physiclaw.core.calibration._common import PreconditionError, grid_positions
from physiclaw.core.calibration.transforms import ViewportShift
from physiclaw.core.geometry.screen import screen_corners
from physiclaw.core.vision.preprocess import rectify_phone_screen
from tests.core.calibration.conftest import make_cal as _make_cal


def _grid_dot_image(rows=5, cols=3, w=600, h=900) -> np.ndarray:
    """Build a frame with red dots at grid_positions × frame size."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for row in CalibrationState.GRID_ROWS_PCT:
        for col in CalibrationState.GRID_COLS_PCT:
            cv2.circle(
                img,
                (int(col * w), int(row * h)),
                radius=10,
                color=(0, 0, 255),
                thickness=-1,
            )
    return img


def test_compute_camera_mapping_succeeds(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.focus_lockable = False
    cam.raw_frame.return_value = _grid_dot_image()
    cal = _make_cal()

    pct_to_cam, cam_size, _ = camera_map_mod.compute_camera_mapping(
        cam, cal, rotation=-1
    )

    assert pct_to_cam.shape == (3, 3)
    assert cam_size == (600, 900)


def test_compute_camera_mapping_camera_dead(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.focus_lockable = False
    cam.raw_frame.return_value = None
    cal = _make_cal()

    with pytest.raises(RuntimeError, match="camera read failed"):
        camera_map_mod.compute_camera_mapping(cam, cal, rotation=-1)


def test_compute_camera_mapping_retries_then_fails(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.focus_lockable = False
    blank = np.zeros((600, 900, 3), dtype=np.uint8)
    cam.raw_frame.return_value = blank
    cal = _make_cal()

    with pytest.raises(RuntimeError, match=r"last saw 0 dots inside the screen"):
        camera_map_mod.compute_camera_mapping(cam, cal, rotation=-1)


def test_compute_camera_mapping_applies_rotation(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.focus_lockable = False
    # The camera returns a frame that is canonical only AFTER the configured
    # rotation is applied — so pre-rotate the canonical grid the opposite way.
    # This is the real scenario: rotation is picked to upright the grid, and
    # only then does sort_dots_to_grid (and the fit gate) line up.
    canonical = _grid_dot_image()
    cam.raw_frame.return_value = cv2.rotate(canonical, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cal = _make_cal()

    rotate_spy = mocker.spy(camera_map_mod.cv2, "rotate")

    pct_to_cam, _, _ = camera_map_mod.compute_camera_mapping(
        cam, cal, rotation=cv2.ROTATE_90_CLOCKWISE
    )

    assert rotate_spy.called
    assert pct_to_cam.shape == (3, 3)


def _draw_corner_cluster(frame: np.ndarray, cx: int, cy: int, d: int = 20) -> None:
    """Draw a 2×2 RGBM corner cluster centered at (cx, cy)."""
    cv2.circle(frame, (cx - d, cy - d), 8, (0, 0, 255), -1)  # R
    cv2.circle(frame, (cx + d, cy - d), 8, (0, 255, 0), -1)  # G
    cv2.circle(frame, (cx + d, cy + d), 8, (255, 0, 0), -1)  # B
    cv2.circle(frame, (cx - d, cy + d), 8, (255, 0, 255), -1)  # M (magenta)


def test_compute_camera_mapping_masks_off_screen_reflection(mocker) -> None:
    # The corner frame bounds the screen; the grid frame carries the 15 dots
    # plus a stray red reflection outside that boundary. The mask drops the
    # reflection so the fit still sees a clean grid and succeeds.
    mocker.patch.object(camera_map_mod.time, "sleep")
    w, h = 600, 900
    corners_frame = np.zeros((h, w, 3), dtype=np.uint8)
    for cx, cy in [(60, 90), (540, 90), (540, 810), (60, 810)]:
        _draw_corner_cluster(corners_frame, cx, cy)
    grid_frame = _grid_dot_image()
    cv2.circle(grid_frame, (10, 450), 10, (0, 0, 255), -1)  # off-screen stray

    cam = MagicMock()
    cam.focus_lockable = False
    cam.raw_frame.side_effect = [corners_frame] + [grid_frame] * 5
    cal = _make_cal()

    pct_to_cam, cam_size, _ = camera_map_mod.compute_camera_mapping(
        cam, cal, rotation=-1
    )

    assert pct_to_cam.shape == (3, 3)
    assert cam_size == (600, 900)


def test_compute_camera_mapping_rejects_mis_corresponded_grid(mocker) -> None:
    # 15 dots are present but one is displaced into another row, so the fit can
    # never line up. The quality gate must reject it rather than return a
    # silently-wrong mapping.
    mocker.patch.object(camera_map_mod.time, "sleep")
    w, h = 600, 900
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    positions = [
        (int(col * w), int(row * h))
        for row in CalibrationState.GRID_ROWS_PCT
        for col in CalibrationState.GRID_COLS_PCT
    ]
    positions[0] = (300, 850)  # displaced far from its grid slot
    for x, y in positions:
        cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)
    cam = MagicMock()
    cam.focus_lockable = False
    cam.raw_frame.return_value = frame
    cal = _make_cal()

    with pytest.raises(RuntimeError, match=r"clean 15-dot grid passing the fit gate"):
        camera_map_mod.compute_camera_mapping(cam, cal, rotation=-1)


def test_compute_camera_mapping_uses_viewport_shift(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.focus_lockable = False
    cam.raw_frame.return_value = _grid_dot_image()
    vshift = ViewportShift(
        offset_x=0,
        offset_y=0,
        dpr=3.0,
        screenshot_width=1170,
        screenshot_height=2532,
    )
    cal = _make_cal(viewport_shift=vshift)
    cal.viewport_pct_to_screenshot_pct.side_effect = lambda c, r: (c, r)

    camera_map_mod.compute_camera_mapping(cam, cal, rotation=-1)

    assert cal.viewport_pct_to_screenshot_pct.call_count == 15


def test_compute_camera_mapping_requires_viewport_shift(mocker) -> None:
    """Same precondition as the arm fit — Mapping B must land in the
    canonical screenshot 0-1 space, never raw viewport 0-1."""
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _make_cal(viewport_shift=None)

    with pytest.raises(RuntimeError, match="Viewport shift not measured"):
        camera_map_mod.compute_camera_mapping(MagicMock(), cal, rotation=-1)


def test_visible_dot_grid_cannot_certify_a_clipped_phone_screen(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    frame = _grid_dot_image()[:, 60:].copy()
    cam = MagicMock(focus_lockable=False)
    cam.raw_frame.return_value = frame

    with pytest.raises(RuntimeError, match="camera sees the whole screen"):
        camera_map_mod.compute_camera_mapping(cam, _make_cal(), rotation=-1)


@pytest.mark.parametrize(
    "tilt", [0.04, 0.30], ids=["mild-perspective", "steep-perspective"]
)
def test_perspective_fit_must_still_rectify_screen_edges(mocker, tilt) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()

    def camera_pixel(x, y):
        offset = np.array([x - 0.5, y - 0.5])
        position = 0.5 + offset * [0.45, 0.70] / (1 + tilt * offset[1])
        return tuple(np.rint(position * [600, 900]).astype(int))

    grid = np.zeros((900, 600, 3), np.uint8)
    for row in cal.GRID_ROWS_PCT:
        for col in cal.GRID_COLS_PCT:
            cv2.circle(grid, camera_pixel(col, row), 10, (0, 0, 255), -1)
    cam = MagicMock(focus_lockable=False)
    cam.raw_frame.return_value = grid
    mapping, size, _ = camera_map_mod.compute_camera_mapping(cam, cal, -1)
    assert mapping.shape == (3, 3)
    target = (0.12, 0.07)
    marker = np.zeros_like(grid)
    cv2.circle(marker, camera_pixel(*target), 5, (255, 0, 0), -1)
    screen = rectify_phone_screen(marker, mapping, size, (600, 900))
    ys, xs = np.nonzero(screen[:, :, 0] > 128)
    assert (xs.mean() / screen.shape[1], ys.mean() / screen.shape[0]) == pytest.approx(
        target, abs=0.005
    )


def test_camera_mapping_rejects_offscreen_grid_before_capture():
    cal = _real_cal()
    cal.screen_dimension["viewport_width"] = 2 * cal.viewport_shift.screenshot_width
    cam = MagicMock()
    with pytest.raises(PreconditionError, match="remeasure the viewport"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)
    cam.raw_frame.assert_not_called()
    assert cal.phase == "idle"


def test_calibrated_viewport_rectifies_to_screenshot_coordinates(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = CalibrationState()
    cal.screen_dimension = {"viewport_width": 370, "viewport_height": 700}
    shift = ViewportShift(30, 140, 3, 1170, 2532)
    cal.viewport_shift = shift
    angle = np.radians(25)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    axes = rotation @ np.diag([300, 650])

    def camera_pixel(screen_pct, scale=1):
        xy = (axes @ (np.array(screen_pct) - 0.5) + [300, 450]) * scale
        return tuple(np.rint(xy).astype(int))

    grid = np.zeros((900, 600, 3), np.uint8)
    for row in cal.GRID_ROWS_PCT:
        for col in cal.GRID_COLS_PCT:
            point = cal.viewport_pct_to_screenshot_pct(col, row)
            cv2.circle(grid, camera_pixel(point), 7, (0, 0, 255), -1)
    cam = MagicMock(focus_lockable=False)
    cam.raw_frame.return_value = cv2.rotate(grid, cv2.ROTATE_90_COUNTERCLOCKWISE)
    mapping, size, _ = camera_map_mod.compute_camera_mapping(
        cam, cal, cv2.ROTATE_90_CLOCKWISE
    )

    # Later the same camera opens at half the resolution. The marker is
    # measured in screenshot coordinates, outside the calibration dot grid.
    live_frame = np.zeros((450, 300, 3), np.uint8)
    target = (0.17, 0.82)
    cv2.circle(live_frame, camera_pixel(target, scale=0.5), 5, (255, 0, 0), -1)
    screen = rectify_phone_screen(live_frame, mapping, size, (1170, 2532))
    ys, xs = np.nonzero(screen[:, :, 0] > 128)
    assert (xs.mean() / screen.shape[1], ys.mean() / screen.shape[0]) == pytest.approx(
        target, abs=0.01
    )


# ---------- focus pin ----------


def _sharp_frame(w=600, h=900) -> np.ndarray:
    """High-variance noise — meters far above BLUR_THRESHOLD."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _searchable_cam(frame: np.ndarray | None) -> MagicMock:
    cam = MagicMock()
    cam.focus_lockable = True
    cam.focus_search_range = (123, 123, 1)
    cam.wait_frames.return_value = True
    cam.raw_frame.return_value = frame
    return cam


def test_pin_focus_returns_none_when_not_lockable() -> None:
    cam = MagicMock()
    cam.focus_lockable = False

    assert camera_map_mod._pin_focus(cam, -1, None) is None
    cam.lock_focus.assert_not_called()
    cam.unlock_focus.assert_called_once()


def test_missing_manual_range_never_saves_an_af_freeze():
    cam = _searchable_cam(_sharp_frame())
    cam.focus_search_range = None
    cam.read_focus.return_value = 504

    assert camera_map_mod._pin_focus(cam, -1, None) is None

    cam.unlock_focus.assert_called_once()
    cam.lock_focus.assert_not_called()
    cam.read_focus.assert_not_called()
    cam.apply_focus.assert_not_called()


def test_calibration_selects_peak_instead_of_first_acceptable_checkerboard(mocker):
    cam = _searchable_cam(_sharp_frame())
    cam.focus_search_range = (480, 576, 1)
    position = 504
    cam.read_focus.return_value = 504
    writes = []

    def apply(value):
        nonlocal position
        position = value
        writes.append(value)
        return True

    cam.apply_focus.side_effect = apply
    mocker.patch.object(
        camera_map_mod,
        "laplacian_variance",
        side_effect=lambda frame: max(100, 1200 - (position - 552) ** 2 * 0.4),
    )

    value = camera_map_mod._pin_focus(cam, -1, None)

    assert value == position == 552
    assert writes[-1] == 552
    cam.lock_focus.assert_not_called()
    cam.read_focus.assert_not_called()


@pytest.mark.parametrize("survives", [False, True])
def test_advertised_search_range_calibrates_without_af_readback(mocker, survives):
    cam = _searchable_cam(_sharp_frame())
    cam.focus_search_range = (10, 110, 5)
    cam.focus_pinned = survives
    position = 10

    def apply(value):
        nonlocal position
        position = value
        return True

    cam.apply_focus.side_effect = apply
    mocker.patch.object(
        camera_map_mod,
        "laplacian_variance",
        side_effect=lambda frame: max(0, 500 - (position - 65) ** 2),
    )

    value = camera_map_mod._pin_focus(cam, -1, None)

    assert value == (65 if survives else None)
    cam.lock_focus.assert_not_called()
    cam.read_focus.assert_not_called()
    assert cam.unlock_focus.call_count == (1 if survives else 2)


def test_search_path_failed_meter_clears_candidate_and_restores_af():
    cam = _searchable_cam(_sharp_frame())
    cam.focus_search_range = (0, 1023, 1)
    cam.apply_focus.return_value = True
    cam.wait_frames.return_value = False

    assert camera_map_mod._pin_focus(cam, -1, None) is None
    assert cam.unlock_focus.call_count >= 2
    cam.lock_focus.assert_not_called()


def test_pin_focus_returns_none_when_scene_never_sharp(caplog) -> None:
    cam = _searchable_cam(np.zeros((900, 600, 3), dtype=np.uint8))

    value = camera_map_mod._pin_focus(cam, -1, None)

    assert value is None
    cam.read_focus.assert_not_called()
    assert any(
        record.levelname == "WARNING"
        and "could not be pinned" in getattr(record, "console_message", "")
        for record in caplog.records
    )


def test_pin_focus_returns_none_when_apply_refused() -> None:
    cam = _searchable_cam(_sharp_frame())
    cam.apply_focus.return_value = False

    value = camera_map_mod._pin_focus(cam, -1, None)

    assert value is None
    assert cam.unlock_focus.call_count >= 2


def test_pin_focus_returns_none_when_applied_position_meters_soft() -> None:
    cam = _searchable_cam(_sharp_frame())

    def apply_and_blur(value: float) -> bool:
        cam.raw_frame.return_value = np.zeros((900, 600, 3), dtype=np.uint8)
        return True

    cam.apply_focus.side_effect = apply_and_blur

    value = camera_map_mod._pin_focus(cam, -1, None)

    assert value is None
    assert cam.unlock_focus.call_count >= 2


def test_pin_focus_meters_only_the_screen_region() -> None:
    # Sharp content inside the corner-fenced screen, dark desk outside —
    # the meter must score the fence's bounding rect, not the full frame.
    frame = np.zeros((900, 600, 3), dtype=np.uint8)
    frame[100:800, 50:550] = _sharp_frame(w=500, h=700)
    poly = np.array([[50, 100], [550, 100], [550, 800], [50, 800]])

    region = camera_map_mod._focus_region(frame, poly)

    assert region.shape[:2] == (701, 501)  # boundingRect is inclusive


def test_focus_region_full_frame_without_fence() -> None:
    frame = np.zeros((900, 600, 3), dtype=np.uint8)

    assert camera_map_mod._focus_region(frame, None) is frame


@pytest.mark.parametrize(
    "frame,settled,polygon,reason",
    [
        (None, True, None, "frame_unavailable"),
        (None, False, None, "frame_settle_timeout"),
        (
            np.zeros((4, 5, 3), dtype=np.uint8),
            True,
            np.array([[20, 20], [30, 20], [30, 30], [20, 30]]),
            "empty_focus_crop",
        ),
    ],
)
def test_focus_meter_failure_records_specific_cause(
    mocker, frame, settled, polygon, reason
):
    cam = _searchable_cam(frame)
    cam.wait_frames.return_value = settled
    record = mocker.patch.object(camera_map_mod, "record_event")

    screen = (
        camera_map_mod._ScreenRegion((5, 4), polygon / (5, 4))
        if polygon is not None
        else None
    )
    result = camera_map_mod._pin_focus(cam, -1, screen)

    observation = next(
        c.kwargs for c in record.call_args_list if c.args[0] == "camera.focus_meter"
    )
    assert result is None
    assert observation["reason"] == reason
    assert observation["status"] == "failed"
    assert observation["summarize"] is True


@pytest.mark.parametrize(
    "lockable,bounds,reason",
    [
        (False, (0, 1, 1), "focus_controls_unavailable"),
        (True, None, "manual_focus_range_unavailable"),
    ],
)
def test_unavailable_focus_records_skip_and_fallback(mocker, lockable, bounds, reason):
    cam = _searchable_cam(None)
    cam.focus_lockable = lockable
    cam.focus_search_range = bounds
    record = mocker.patch.object(camera_map_mod, "record_event")

    result = camera_map_mod._pin_focus(cam, -1, None)

    assert result is None
    assert record.call_args.args == ("camera.focus_result",)
    assert record.call_args.kwargs == {
        "summarize": True,
        "status": "skipped",
        "reason": reason,
        "value": None,
        "pinned": False,
        "fallback": "autofocus_requested",
    }


def test_compute_camera_mapping_pins_during_the_focus_phase(mocker) -> None:
    # The pin must run while the dedicated checkerboard page is up, with
    # the grid phase following for dot detection (see hardware/focus.py).
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.raw_frame.return_value = _grid_dot_image()
    cal = _make_cal()
    events: list[str] = []
    mocker.patch.object(cal, "set_phase", side_effect=lambda p, **kw: events.append(p))
    mocker.patch.object(
        camera_map_mod, "_pin_focus", side_effect=lambda *a, **kw: events.append("PIN")
    )

    camera_map_mod.compute_camera_mapping(cam, cal, rotation=-1)

    assert events[:4] == ["corners", "focus", "PIN", "grid"]


def test_compute_camera_mapping_returns_pinned_focus(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cam = MagicMock()
    cam.focus_lockable = False
    cam.raw_frame.return_value = _grid_dot_image()
    cal = _make_cal()
    mocker.patch.object(camera_map_mod, "_pin_focus", return_value=42.0)

    _, _, cam_focus = camera_map_mod.compute_camera_mapping(cam, cal, rotation=-1)

    assert cam_focus == 42.0


class _PhaseCamera:
    """Device boundary fake: real images/focus metering, no native hardware."""

    focus_lockable = True
    focus_search_range = (42, 42, 1)
    exposure_tunable = False

    @property
    def focus_pinned(self):
        return self.applied

    def __init__(self, cal, *, corners=None, grid=None):
        self.cal = cal
        self.frames = {
            "corners": np.zeros((900, 600, 3), np.uint8)
            if corners is None
            else corners,
            "focus": _sharp_frame(),
            "grid": _grid_dot_image() if grid is None else grid,
        }
        self.frozen = False
        self.applied = False
        self.unlocks = 0

    def raw_frame(self):
        return self.frames[self.cal.phase]

    def wait_frames(self, *args, **kwargs):
        return True

    def unlock_focus(self):
        self.frozen = self.applied = False
        self.unlocks += 1

    def apply_focus(self, value):
        self.frozen = self.applied = True
        return True


def _real_cal():
    cal = CalibrationState()
    cal.viewport_shift = ViewportShift(0, 0, 1, 600, 900)
    cal.screen_dimension = {"viewport_width": 600, "viewport_height": 900}
    return cal


class _WashedGridCamera(_PhaseCamera):
    """A sharp lens whose firmware AE washes the grid dots to white."""

    exposure_tunable = True

    def __init__(self, cal, *, honors_exposure_writes=True, rotation=-1):
        super().__init__(cal, grid=np.full((900, 600, 3), 255, np.uint8))
        recovered = _grid_dot_image()
        recovered[np.all(recovered == 0, axis=2)] = 215
        if rotation == cv2.ROTATE_90_COUNTERCLOCKWISE:
            self.frames = {
                phase: cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                for phase, frame in self.frames.items()
            }
            recovered = cv2.rotate(recovered, cv2.ROTATE_90_CLOCKWISE)
        self.recovered = recovered
        self.honors_exposure_writes = honors_exposure_writes
        self.manual_exposures = []
        self.auto_requests = 0

    def set_auto_exposure(self):
        self.auto_requests += 1

    def set_manual_exposure(self, value):
        self.manual_exposures.append(value)
        if self.honors_exposure_writes:
            self.frames["grid"] = self.recovered


@pytest.mark.parametrize("rotation", [-1, cv2.ROTATE_90_COUNTERCLOCKWISE])
def test_mapping_recovers_washed_out_grid_without_changing_verified_focus(
    mocker, rotation
):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _WashedGridCamera(cal, rotation=rotation)

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, rotation)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (600, 900)
    assert focus == 42
    assert cam.applied and cam.frozen
    assert cam.manual_exposures == [camera_map_mod.CONFIG.camera.exposure]


def test_mapping_rescales_corner_fence_for_focus_grid_and_exposure(mocker):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _WashedGridCamera(cal)
    cam.frames["corners"] = _corner_frame([(60, 90), (540, 90), (540, 810), (60, 810)])
    cam.frames["focus"] = _sharp_frame(w=800, h=1200)
    cam.frames["grid"] = np.full((450, 300, 3), 255, np.uint8)
    cam.recovered = _grid_dot_image(w=1200, h=1800)
    cam.recovered[np.all(cam.recovered == 0, axis=2)] = 215
    crop = mocker.spy(camera_map_mod, "_focus_region")

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (1200, 1800) and focus == 42
    assert cam.manual_exposures
    regions = {}
    for call in crop.call_args_list:
        frame, polygon = call.args
        h, w = frame.shape[:2]
        regions[(w, h)] = polygon / (w, h)
    assert set(regions) == {(800, 1200), (300, 450), (1200, 1800)}
    for polygon in regions.values():
        np.testing.assert_allclose(polygon, regions[(300, 450)])


def test_detect_screen_region_returns_polygon_in_rotated_camera_pixels():
    positions = [(60, 90), (540, 90), (540, 810), (60, 810)]
    cam = MagicMock()
    cam.raw_frame.return_value = cv2.rotate(
        _corner_frame(positions), cv2.ROTATE_90_CLOCKWISE
    )
    polygon = camera_map_mod._detect_screen_region(cam, cv2.ROTATE_90_COUNTERCLOCKWISE)
    np.testing.assert_allclose(polygon.mean(axis=0), [300, 450], atol=0.01)


@pytest.mark.parametrize("phase", ["focus", "grid"])
def test_mapping_rejects_aspect_change_even_without_corner_fence(mocker, phase):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    cam.frames[phase] = np.zeros((600, 900, 3), np.uint8)

    with pytest.raises(ValueError, match="Camera aspect changed"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)
    assert not cam.focus_pinned


@pytest.mark.parametrize("missing_frames", [0, 1, 2, 3])
def test_grid_checks_recovered_exposure_even_after_earlier_missing_frames(
    mocker, missing_frames
):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _WashedGridCamera(cal)
    original_read = cam.raw_frame
    grid_reads = 0

    def read():
        nonlocal grid_reads
        if cal.phase == "grid":
            grid_reads += 1
            if grid_reads <= missing_frames:
                return None
        return original_read()

    mocker.patch.object(cam, "raw_frame", side_effect=read)

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (600, 900) and focus == 42
    assert cam.applied and cam.frozen
    assert cam.manual_exposures == [camera_map_mod.CONFIG.camera.exposure]


def test_grid_exposure_recovery_remains_available_after_an_incomplete_good_frame(
    mocker,
):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _WashedGridCamera(cal)
    incomplete = cam.recovered.copy()
    incomplete[:300] = 215
    original_read = cam.raw_frame
    grid_reads = 0

    def read():
        nonlocal grid_reads
        if cal.phase == "grid":
            grid_reads += 1
            if grid_reads == 1:
                return incomplete
        return original_read()

    mocker.patch.object(cam, "raw_frame", side_effect=read)

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (600, 900) and focus == 42
    assert cam.manual_exposures == [camera_map_mod.CONFIG.camera.exposure]


def test_grid_exposure_recovery_handles_clipping_despite_sharp_bezel_texture(mocker):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _WashedGridCamera(cal)
    cam.frames["grid"][:, :60] = _sharp_frame(w=60) // 2
    quality = camera_map_mod.assess(cam.frames["grid"])
    assert not quality.blown
    assert quality.clip_pct > camera_map_mod.exposure.TUNE_CLIP_PCT

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (600, 900) and focus == 42
    assert cam.manual_exposures == [camera_map_mod.CONFIG.camera.exposure]


@pytest.mark.parametrize("prefer_auto", [False, True])
def test_grid_exposure_recovery_is_bounded_when_driver_ignores_writes(
    mocker, prefer_auto
):
    mocker.patch.object(camera_map_mod.time, "sleep")
    mocker.patch.object(camera_map_mod.CONFIG.camera, "auto_exposure", prefer_auto)
    cal = _real_cal()
    cam = _WashedGridCamera(cal, honors_exposure_writes=False)
    recovery = mocker.spy(camera_map_mod, "_recover_grid_exposure")
    detection = mocker.spy(camera_map_mod, "detect_red_dots")

    with pytest.raises(RuntimeError, match="15-dot grid"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert 1 <= len(cam.manual_exposures) <= camera_map_mod.exposure.MAX_STEPS
    assert recovery.call_count == 1
    assert detection.call_count == 5
    if prefer_auto:
        assert cam.auto_requests >= 2
    else:
        assert cam.auto_requests == 0
    assert not cam.applied and not cam.frozen


@pytest.mark.parametrize("displaced", [False, True], ids=["missing-dot", "bad-fit"])
def test_recovered_exposure_still_requires_a_complete_grid_passing_the_fit_gate(
    mocker, displaced
):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _WashedGridCamera(cal)
    cv2.circle(cam.recovered, (150, 180), 11, (215, 215, 215), -1)
    if displaced:
        cv2.circle(cam.recovered, (300, 850), 10, (0, 0, 255), -1)

    with pytest.raises(RuntimeError, match="clean 15-dot grid passing the fit gate"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cam.manual_exposures == [camera_map_mod.CONFIG.camera.exposure]
    assert not cam.applied and not cam.frozen


@pytest.mark.parametrize("prefer_auto", [False, True])
def test_grid_exposure_write_failure_restores_mode_and_releases_focus(
    mocker, prefer_auto
):
    mocker.patch.object(camera_map_mod.time, "sleep")
    mocker.patch.object(camera_map_mod.CONFIG.camera, "auto_exposure", prefer_auto)
    cal = _real_cal()
    cam = _WashedGridCamera(cal)
    mocker.patch.object(
        cam, "set_manual_exposure", side_effect=OSError("USB write failed")
    )

    with pytest.raises(OSError, match="USB write failed"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    if prefer_auto:
        assert cam.auto_requests >= 2
    else:
        assert cam.auto_requests == 0
    assert not cam.applied and not cam.frozen


def _corner_frame(positions):
    frame = np.zeros((900, 600, 3), np.uint8)
    for x, y in positions:
        _draw_corner_cluster(frame, x, y)
    return frame


@pytest.mark.parametrize(
    "positions",
    [
        [(60, 90), (540, 90)],
        [(60, 90), (540, 300)],
        [(60, 90), (540, 90), (540, 810)],
    ],
)
def test_regression_partial_corners_do_not_clip_complete_grid(
    mocker, positions
) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal, corners=_corner_frame(positions))

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (600, 900)
    assert focus == 42.0
    assert cam.frozen and cam.applied


def test_regression_expanded_focus_crop_clamps_negative_bounds(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    mocker.patch.object(
        camera_map_mod,
        "detect_screen_corners",
        return_value=[(5, 5), (595, 5), (595, 895), (5, 895)],
    )
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    cam.frames["focus"][:, 300:] = 0

    _, _, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert focus == 42
    assert cam.frozen and cam.applied


@pytest.mark.parametrize(
    "positions",
    [
        [(60, 90), (540, 90), (540, 810), (400, 300)],
        [(60, 90), (200, 90), (400, 90), (540, 90)],
    ],
)
def test_camera_mapping_ignores_degenerate_four_corner_fence(mocker, positions) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    mocker.patch.object(camera_map_mod, "detect_screen_corners", return_value=positions)
    cal = _real_cal()
    cam = _PhaseCamera(cal)

    mapping, size, focus = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert np.allclose(mapping, np.eye(3), atol=1e-6)
    assert size == (600, 900)
    assert focus == 42


def test_focus_crop_outside_frame_fails_mapping_without_opencv_assertion(
    mocker,
) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    mocker.patch.object(
        camera_map_mod,
        "detect_screen_corners",
        return_value=[(-900, -900), (-600, -900), (-600, -600), (-900, -600)],
    )
    cal = _real_cal()
    cam = _PhaseCamera(cal)

    with pytest.raises(RuntimeError, match="clean 15-dot grid"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cam.frozen is False
    assert cam.applied is False


def _fail_camera_stage(mocker, cam, stage, failure):
    read = cam.raw_frame

    def failed_frame():
        if (stage == "verification" and cam.applied) or (
            stage == "grid" and cam.cal.phase == "grid"
        ):
            raise failure
        return read()

    target = "raw_frame" if stage in ("verification", "grid") else stage
    effect = failed_frame if target == "raw_frame" else failure
    mocker.patch.object(cam, target, side_effect=effect)


@pytest.mark.parametrize(
    "stage", ["wait_frames", "apply_focus", "verification", "grid"]
)
@pytest.mark.parametrize(
    "failure", [OSError("device failed"), KeyboardInterrupt("cancelled")]
)
def test_regression_mapping_failures_restore_autofocus(mocker, stage, failure) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    _fail_camera_stage(mocker, cam, stage, failure)

    with pytest.raises(type(failure), match=str(failure)):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cam.frozen is False
    assert cam.applied is False
    assert cam.unlocks >= 2


def test_regression_exhausted_grid_fit_releases_successful_focus_pin(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal, grid=np.zeros((900, 600, 3), np.uint8))

    with pytest.raises(RuntimeError, match="clean 15-dot grid"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cam.frozen is False
    assert cam.applied is False


@pytest.mark.parametrize("stage", ["verification", "grid"])
def test_mapping_does_not_save_focus_lost_during_reconnect(mocker, stage):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    read = cam.raw_frame

    def reconnected_frame():
        # Model a reconnect whose focus restore failed. AF still produces
        # sharp pixels and a usable grid; neither proves a surviving pin.
        if (stage == "verification" and cam.applied) or (
            stage == "grid" and cal.phase == "grid"
        ):
            cam.frozen = cam.applied = False
        return read()

    mocker.patch.object(cam, "raw_frame", side_effect=reconnected_frame)

    mapping, size, position = camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert mapping is not None and size == (600, 900)
    assert position is None
    assert not cam.frozen and not cam.applied
    assert cam.unlocks >= 2


def test_mapping_cleanup_failure_preserves_original_exception(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    mocker.patch.object(cam, "apply_focus", side_effect=KeyboardInterrupt("original"))
    cleanup = mocker.patch.object(
        cam, "unlock_focus", side_effect=[None, OSError("cleanup")]
    )

    with pytest.raises(KeyboardInterrupt, match="original"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cleanup.call_count >= 2


def test_mapping_cleanup_does_not_depend_on_current_focus_capability(mocker):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    mocker.patch.object(cam, "apply_focus", side_effect=KeyboardInterrupt("original"))
    capability = mocker.patch.object(
        _PhaseCamera,
        "focus_lockable",
        new_callable=PropertyMock,
        side_effect=[True, OSError("capability query failed")],
    )

    with pytest.raises(KeyboardInterrupt, match="original"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    capability.assert_called_once()
    assert not cam.frozen and not cam.applied
    assert cam.unlocks >= 2


@pytest.mark.parametrize("stage", ["corners", "focus"])
def test_mapping_failure_before_focus_step_releases_previous_pin(mocker, stage):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    cam = _PhaseCamera(cal)
    cam.frozen = cam.applied = True
    set_phase = cal.set_phase

    def fail_phase(phase):
        if phase == stage:
            raise OSError("phone disconnected")
        set_phase(phase)

    mocker.patch.object(cal, "set_phase", side_effect=fail_phase)

    with pytest.raises(OSError, match="phone disconnected"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert not cam.frozen and not cam.applied
    assert cam.unlocks == 1


@pytest.mark.parametrize(
    "mapping",
    [
        np.full((3, 3), np.nan),
        np.zeros((3, 3)),
        np.eye(3) * 1e-320,
    ],
)
def test_camera_mapping_rejects_unusable_fit_and_releases_lens(mocker, mapping) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    mocker.patch.object(
        camera_map_mod.cv2, "findHomography", return_value=(mapping, np.ones((15, 1)))
    )
    cal = _real_cal()
    cam = _PhaseCamera(cal)

    with pytest.raises(RuntimeError, match="clean 15-dot grid"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cam.frozen is False


def _compressed_grid():
    frame = np.zeros((1800, 1200, 3), np.uint8)
    for row in CalibrationState.GRID_ROWS_PCT:
        for col in CalibrationState.GRID_COLS_PCT:
            center = (int(col * 1200), int(900 + (row - 0.5) * 150))
            cv2.circle(frame, center, 5, (0, 0, 255), -1)
    return frame


def test_camera_mapping_rejects_singular_fit_despite_small_residual(mocker) -> None:
    mocker.patch.object(camera_map_mod.time, "sleep")
    # A nearly edge-on grid can have small residual even if the native fit
    # collapses one axis completely. Such a mapping cannot be inverted.
    mocker.patch.object(
        camera_map_mod.cv2,
        "findHomography",
        return_value=(np.diag([1.0, 0.0, 1.0]), np.ones((15, 1))),
    )
    cal = _real_cal()
    cam = _PhaseCamera(cal, grid=_compressed_grid())

    with pytest.raises(RuntimeError, match="clean 15-dot grid"):
        camera_map_mod.compute_camera_mapping(cam, cal, -1)

    assert cam.frozen is False


def test_noisy_flat_grid_uses_homography():
    screen = np.array(list(grid_positions(_make_cal())))
    camera = screen * [0.46, 0.67] + [0.23, 0.15]
    camera += np.random.default_rng(41).normal(0, 0.0004, camera.shape)
    mapping, count, _ = camera_map_mod._fit_grid_mapping(screen, camera)
    assert count == 15
    assert mapping is not None and mapping.shape == (3, 3)
    np.testing.assert_allclose(
        screen_corners(mapping),
        [[0.23, 0.69, 0.69, 0.23], [0.15, 0.15, 0.82, 0.82]],
        atol=0.002,
    )


def test_perspective_render_tracks_normalized_targets_after_resolution_change():
    mapping = np.array([[0.51, 0.03, 0.19], [-0.02, 0.6, 0.22], [-0.02, 0.035, 1.0]])
    original = mapping.copy()
    for width, height in [(800, 1200), (1600, 2400)]:
        for x, y in [
            (0.06, 0.07),
            (0.92, 0.92),
            (0.88, 0.08),
            (0.08, 0.91),
            (0.5, 0.5),
        ]:
            frame = np.zeros((height, width), np.uint8)
            u, v, d = mapping @ [x, y, 1.0]
            cv2.circle(frame, (round(width * u / d), round(height * v / d)), 5, 255, -1)
            image = rectify_phone_screen(frame, mapping, (800, 1200), (430, 932))
            yy, xx = np.nonzero(image > 128)
            assert (
                xx.mean() / image.shape[1],
                yy.mean() / image.shape[0],
            ) == pytest.approx((x, y), abs=0.002)
    np.testing.assert_array_equal(mapping, original)


@pytest.mark.parametrize("offset, accepted", [(0.02, True), (0.06, False)])
def test_single_outlier_must_still_meet_reprojection_limit(mocker, offset, accepted):
    mocker.patch.object(camera_map_mod.time, "sleep")
    cal = _real_cal()
    screen = np.array(list(grid_positions(cal)))
    camera = 0.2 + 0.55 * screen / (1 + 0.035 * screen[:, 1:])
    camera[0, 0] += offset
    grid = np.zeros((900, 600, 3), np.uint8)
    for pixel in np.rint(camera * [600, 900]).astype(int):
        cv2.circle(grid, tuple(pixel), 10, (0, 0, 255), -1)
    cam = MagicMock(focus_lockable=False)
    cam.raw_frame.return_value = grid
    if accepted:
        mapping, _, _ = camera_map_mod.compute_camera_mapping(cam, cal, -1)
        assert mapping.shape == (3, 3)
    else:
        with pytest.raises(RuntimeError, match="clean 15-dot grid"):
            camera_map_mod.compute_camera_mapping(cam, cal, -1)
