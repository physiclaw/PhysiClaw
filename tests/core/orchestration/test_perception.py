"""Tests for `physiclaw.core.orchestration.perception` — Perception.

Lazy detectors, frame acquisition, the watchdog poll, and the exposure
tune. Uses a real HardwareRig with mocked devices (conftest `wire_rig`)
so the lock semantics (tune skips when busy, releases after) are
exercised for real.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from physiclaw.common.config import CONFIG
from physiclaw.common.listing import decode_elements
from physiclaw.core.calibration import Calibration
from physiclaw.core.hardware import exposure
from physiclaw.core.hardware.exposure import TuneResult
from physiclaw.core.orchestration import perception as perception_mod
from physiclaw.core.orchestration.perception import Perception
from physiclaw.core.orchestration.rig import HardwareRig
from physiclaw.core.vision import quality
from physiclaw.core.vision.icon_detect import Element
from physiclaw.core.vision.ocr import TextResult
from physiclaw.core.vision.quality import QualityReport
from tests.timing_helpers import WAIT_TIMEOUT

# ---------- Fixtures ----------


@pytest.fixture
def rig(wire_rig) -> HardwareRig:
    r = HardwareRig()
    wire_rig(r)
    return r


@pytest.fixture
def per(rig: HardwareRig) -> Perception:
    return Perception(rig)


class _DelayedExposureCamera:
    """Fresh publications can still contain buffered pre-write pixels."""

    exposure_tunable = True
    focus_pinned = True

    def __init__(self, lag_frames):
        self.lag_frames = lag_frames
        self.frame_seq = 0
        self.exposure = -6
        self.pending = []
        self.manual_requests = []
        self.auto_requests = 0
        self.waits = []

    def set_manual_exposure(self, value):
        self.manual_requests.append(value)
        self.pending.append((self.frame_seq + self.lag_frames, value))

    def set_auto_exposure(self):
        self.auto_requests += 1

    def wait_frames(self, count, timeout):
        self.waits.append((count, timeout))
        self.frame_seq += count
        while self.pending and self.pending[0][0] <= self.frame_seq:
            _, self.exposure = self.pending.pop(0)
        return True

    def rotated_frame(self):
        # The surrounding dark desk must not influence the screen meter.
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        frame[20:60, 20:60] = {-8: 3, -7: 7, -6: 10, -5: 15, -4: 32}[self.exposure]
        return frame


# ---------- lazy detectors ----------


def test_ocr_reader_lazy_caches(mocker, per: Perception) -> None:
    fake = MagicMock()
    spy = mocker.patch.object(perception_mod, "OCRReader", return_value=fake)

    a = per.ocr_reader()
    b = per.ocr_reader()

    assert a is fake
    assert b is fake
    spy.assert_called_once()


def test_icon_detector_lazy_caches(mocker, per: Perception) -> None:
    fake = MagicMock()
    spy = mocker.patch.object(perception_mod, "IconDetector", return_value=fake)

    a = per.icon_detector()
    b = per.icon_detector()

    assert a is fake
    assert b is fake
    spy.assert_called_once()


def test_camera_view_raises_when_snapshot_none(rig, per: Perception) -> None:
    rig._cam.snapshot.return_value = None

    with pytest.raises(RuntimeError, match="Camera capture failed"):
        per.camera_view()


def test_camera_view_raises_before_camera_connect(per: Perception, rig) -> None:
    # The rig's honest accessor speaks, not an AttributeError on None.
    rig._cam = None

    with pytest.raises(RuntimeError, match="Camera not connected"):
        per.camera_view()


def test_camera_view_returns_frame(rig, per: Perception) -> None:
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    rig._cam.snapshot.return_value = frame

    assert per.camera_view() is frame


def test_cropped_snapshot_preserves_the_selected_pixels_publication_time(
    mocker, rig, per
):
    from physiclaw.core.hardware.frame_reader import PublishedFrame

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cropped = np.zeros((2, 2, 3), dtype=np.uint8)
    rig._cam.snapshot_with_time.side_effect = None
    rig._cam.snapshot_with_time.return_value = PublishedFrame(frame, 123.0)
    crop = mocker.patch.object(
        perception_mod, "rectify_phone_screen", return_value=cropped
    )

    rig.calibration.screenshot_size = (20, 40)
    sample = per.cropped_snapshot()

    assert sample.frame is cropped
    assert sample.published_at == 123.0
    crop.assert_called_once_with(
        frame, rig.transforms.pct_to_cam, rig.transforms.cam_size, (20, 40)
    )


def test_preview_does_not_fall_back_to_snapshot_when_missing(rig, per):
    rig._cam.preview_with_time.return_value = None
    with pytest.raises(RuntimeError, match="Camera capture failed"):
        per.preview()
    rig._cam.snapshot_with_time.assert_not_called()


def test_preview_rectifies_meters_and_encodes_each_publication_once(mocker, per, rig):
    from physiclaw.core.hardware.frame_reader import PublishedFrame

    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    first = PublishedFrame(pixels, 123.0)
    second = PublishedFrame(pixels, 124.0)
    rig.cam.preview_with_time.side_effect = [first, second]
    crop = mocker.patch.object(
        perception_mod, "rectify_phone_screen", return_value=pixels
    )
    encode = mocker.patch.object(
        perception_mod, "encode_view_jpeg", return_value=b"jpeg"
    )
    meter = mocker.Mock()

    previous = per.preview(on_frame=meter)
    current = per.preview(previous_at=previous.published_at, on_frame=meter)

    assert previous.published_at == first.published_at
    assert current.published_at == second.published_at
    assert (
        rig.cam.preview_with_time.call_args.kwargs["previous_at"] == first.published_at
    )
    assert crop.call_count == encode.call_count == 2
    assert meter.call_args_list == [mocker.call(first), mocker.call(second)]


# ---------- detect / _ocr_elements ----------


def test_detect_degrades_to_icons_when_ocr_construction_fails(
    mocker, per: Perception
) -> None:
    """Views keep returning icons after one failed OCR load. The keypad requires OCR."""
    per._icon_detector = MagicMock()
    per._icon_detector.detect.return_value = [Element((10, 10, 35, 35), 0.95)]
    ctor = mocker.patch.object(
        perception_mod, "OCRReader", side_effect=RuntimeError("corrupt model")
    )
    mocker.patch("physiclaw.core.vision.ocr.OCRReader", ctor)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    for _ in range(2):
        listing, _ = per.detect(frame)
        assert [e.kind for e in decode_elements(listing)] == ["icon"]
    ctor.assert_called_once()
    with pytest.raises(RuntimeError, match="corrupt model"):
        per.ocr_reader()


@pytest.mark.parametrize(
    "error", [FileNotFoundError("no icon model"), cv2.error("invalid ONNX")]
)
def test_icon_model_load_failure_preserves_pixels_and_ocr_and_recovers(
    mocker, per, error
):
    frame = np.full((100, 100, 3), 90, dtype=np.uint8)
    per._ocr_reader = MagicMock()
    per._ocr_reader.read.return_value = [TextResult("Clock", (10, 60, 35, 78), 0.95)]
    model = MagicMock()
    model.detect.return_value = [Element((10, 10, 35, 35), 0.95)]
    load = mocker.patch.object(
        perception_mod, "IconDetector", side_effect=[error, model]
    )

    listing, image = per.detect(frame)
    assert [(e.kind, e.label) for e in decode_elements(listing)] == [("text", "Clock")]
    assert image is frame

    for _ in range(2):
        listing, _ = per.detect(frame)
        assert [e.kind for e in decode_elements(listing)] == ["icon", "text"]
    assert (
        load.call_count == 2
    )  # Once repaired, the same loaded model serves both frames.


def test_detect_calls_ui_pipeline(mocker, per: Perception) -> None:
    per._ocr_reader = MagicMock()
    per._icon_detector = MagicMock()
    elements = [{"id": 0}]
    annotated = np.zeros((4, 4, 3), dtype=np.uint8)
    mocker.patch.object(
        perception_mod,
        "detect_ui_elements",
        return_value=(elements, annotated),
    )
    mocker.patch.object(perception_mod, "format_elements", return_value="LISTING")

    listing, ann = per.detect(np.zeros((4, 4, 3), dtype=np.uint8))

    assert listing == "LISTING"
    assert ann is annotated


def test_keypad_ocr_normalizes_boxes_on_the_rectified_image(rig, per: Perception):
    # Screen (0.4, 0.3) appears at camera pixel (28, 8) before rectification.
    transforms = rig.require_transforms()
    transforms.cam_size = (40, 20)
    transforms.pct_to_cam = np.array([[0, -1, 1], [1, 0, 0], [0, 0, 1]], dtype=float)
    rig.calibration.screenshot_size = (20, 40)
    frame = np.zeros((20, 40, 3), dtype=np.uint8)
    frame[8, 28] = 255
    reader = MagicMock()
    reader.read.return_value = [
        TextResult("1", (6, 10, 10, 14), 0.98),
        TextResult("2", (-5, 12, -1, 15), 0.98),
    ]
    per._ocr_reader = reader

    assert per._ocr_elements(frame, max_edge=900) == [
        {"label": "1", "bbox": [0.3, 0.25, 0.5, 0.35]}
    ]
    screen = reader.read.call_args.args[0]
    assert screen.shape == (40, 20, 3)
    assert np.all(screen[12, 8] == 255)
    assert reader.read.call_args.kwargs == {"max_edge": 900}


def _wire_numpad_poll(mocker, rig):
    """Stub the poll's acquisition — a stock camera frame and patched
    sleep (returned for cadence assertions). Tests stub `_ocr_elements`
    / `find_numpad_digit` for the detection result."""
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    rig._cam.snapshot.return_value = frame
    return mocker.patch.object(time, "sleep")


def test_wait_for_numpad_digit_polls_until_found(mocker, rig, per: Perception) -> None:
    _wire_numpad_poll(mocker, rig)
    bbox = [0.1, 0.1, 0.2, 0.2]
    ocr = mocker.patch.object(
        per, "_ocr_elements", side_effect=[[], [], [{"hit": True}]]
    )
    mocker.patch.object(
        perception_mod,
        "find_numpad_digit",
        side_effect=lambda els, d: bbox if els else None,
    )

    rig.acquire()
    out = per.wait_for_numpad_digit("1")
    rig.release()

    assert out == bbox
    assert ocr.call_count == 3


def test_wait_for_numpad_digit_gives_up_at_timeout(
    mocker, rig, per: Perception
) -> None:
    sleep = _wire_numpad_poll(mocker, rig)
    mocker.patch.object(perception_mod, "find_numpad_digit", return_value=None)
    # Fake clock: a real monotonic would busy-spin the no-op-sleep loop
    # for the whole timeout, recording thousands of mock calls for the
    # same deterministic iterations. The sleep side-effect advances the
    # clock past the timeout so the loop terminates.
    clock = {"now": 0.0}
    mocker.patch.object(time, "monotonic", side_effect=lambda: clock["now"])
    sleep.side_effect = lambda s: clock.__setitem__("now", clock["now"] + s)

    def ocr_pass(frame, max_edge=None) -> list[TextResult]:
        clock["now"] += 0.03
        return []

    ocr = mocker.patch.object(per, "_ocr_elements", side_effect=ocr_pass)

    rig.acquire()
    out = per.wait_for_numpad_digit("1", timeout=0.05)
    rig.release()

    assert out is None
    assert ocr.called


def test_watch_returns_no_wake_when_frame_none(rig, per: Perception) -> None:
    rig._cam.rotated_frame.return_value = None

    out = per.watch()

    assert out == {"wake": False, "reason": ""}


def test_watch_polls_watchdog_with_frame(rig, per: Perception) -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    rig.calibration.screenshot_size = (1170, 2532)
    rig._cam.rotated_frame.return_value = frame
    per._watchdog = MagicMock()
    per._watchdog.poll.return_value = {"wake": True, "reason": "screen change"}

    out = per.watch()

    assert out == {"wake": True, "reason": "screen change"}
    per._watchdog.poll.assert_called_once_with(frame, rig.transforms, (1170, 2532))


# ---------- tune_exposure ----------


def _tune_ok() -> TuneResult:
    from physiclaw.core.hardware.exposure import TuneResult

    return TuneResult(mode="auto", exposure=None, ok=True, detail="in band")


def test_tune_exposure_noop_without_camera(mocker, rig, per: Perception) -> None:
    rig._cam = None
    conv = mocker.patch.object(exposure, "converge")

    per.tune_exposure()  # no camera — silently returns

    conv.assert_not_called()


def test_tune_exposure_noop_when_platform_not_tunable(
    mocker, rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = False
    conv = mocker.patch.object(exposure, "converge")

    per.tune_exposure()  # the macOS path

    conv.assert_not_called()


def test_tune_exposure_skips_when_busy(mocker, rig, per: Perception) -> None:
    rig._cam.exposure_tunable = True
    conv = mocker.patch.object(exposure, "converge")
    rig.acquire()
    try:
        per.tune_exposure()
    finally:
        rig.release()

    conv.assert_not_called()


def test_tune_exposure_runs_converge_and_releases_lock(
    mocker, rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    conv = mocker.patch.object(
        exposure,
        "converge",
        return_value=_tune_ok(),
    )

    per.tune_exposure()

    conv.assert_called_once()
    kwargs = conv.call_args.kwargs
    from physiclaw.common.config import CONFIG

    assert kwargs["start"] == CONFIG.camera.exposure
    assert kwargs["prefer_auto"] == CONFIG.camera.auto_exposure
    # Setters are the camera's own bound methods.
    args = conv.call_args.args
    assert args[1] == rig._cam.set_auto_exposure
    assert args[2] == rig._cam.set_manual_exposure
    rig.acquire()  # lock released after the tune
    rig.release()


def test_tune_exposure_meter_measures_the_same_tilted_screen_as_peek(
    mocker, rig, per: Perception
) -> None:
    # The lit screen occupies less than half its axis-aligned bounding box.
    corners = np.array([[142, 46], [174, 78], [78, 174], [46, 142]], dtype=np.int32)
    mapping = np.array([[32, -96, 142], [32, 96, 46], [0, 0, 220]]) / 220
    rig.calibration = Calibration(
        pct_to_grbl=np.eye(2, 3), pct_to_cam=mapping, cam_size=(220, 220)
    )
    frame = np.full((220, 220, 3), 3, dtype=np.uint8)
    cv2.fillConvexPoly(frame, corners, (135, 135, 135))
    rig._cam.exposure_tunable = True
    rig._cam.wait_frames.return_value = True
    rig._cam.rotated_frame.return_value = frame
    rig._cam.snapshot.return_value = frame
    conv = mocker.patch.object(
        exposure,
        "converge",
        return_value=_tune_ok(),
    )

    per.tune_exposure()

    meter = conv.call_args.args[0]
    report = meter()
    assert report.median_luma == 135
    assert report == quality.assess(per.cropped_snapshot().frame)


def test_tune_exposure_meter_fails_open_on_stalled_reader(
    mocker, rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    rig._cam.wait_frames.return_value = False  # reader stalled
    conv = mocker.patch.object(
        exposure,
        "converge",
        return_value=_tune_ok(),
    )

    per.tune_exposure()

    assert conv.call_args.args[0]() is None


def test_tune_exposure_swallows_converge_crash(mocker, rig, per: Perception) -> None:
    rig._cam.exposure_tunable = True
    mocker.patch.object(
        exposure,
        "converge",
        side_effect=RuntimeError("boom"),
    )

    per.tune_exposure()

    rig.acquire()  # and the lock is not leaked
    rig.release()


# ---------- re-tune policy (on_quality_report) ----------


def _report(median: float = 120.0, clip: float = 0.0) -> QualityReport:

    return QualityReport(sharpness=500.0, clip_pct=clip, median_luma=median)


def _deferred() -> TuneResult:

    return TuneResult(
        mode="auto", exposure=None, ok=False, detail="deferred", deferred=True
    )


BLOWN_REPORT = _report(median=150.0, clip=0.3)


def test_on_quality_noop_when_not_tunable(mocker, rig, per: Perception) -> None:
    rig._cam.exposure_tunable = False
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(BLOWN_REPORT, streak=3)

    sched.assert_not_called()


def test_needs_inline_fix_true_on_blown_view(rig, per: Perception) -> None:
    rig._cam.exposure_tunable = True

    assert per.needs_inline_fix(BLOWN_REPORT) is True


def test_needs_inline_fix_true_on_bright_view_after_deferred_tune(
    rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    per._last_tune = _deferred()

    assert per.needs_inline_fix(_report(median=120.0)) is True


def test_needs_inline_fix_false_on_dark_view_after_deferred_tune(
    rig, per: Perception
) -> None:
    # Still no reference — the lock screen is what deferred the tune.
    rig._cam.exposure_tunable = True
    per._last_tune = _deferred()

    assert per.needs_inline_fix(_report(median=5.0)) is False


def test_needs_inline_fix_false_on_clean_view_after_completed_tune(
    rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    per._last_tune = _tune_ok()

    assert per.needs_inline_fix(_report(median=120.0)) is False


def test_needs_inline_fix_false_when_not_tunable(rig, per: Perception) -> None:
    rig._cam.exposure_tunable = False

    assert per.needs_inline_fix(BLOWN_REPORT) is False


def test_single_blown_view_schedules_retune(mocker, rig, per: Perception) -> None:
    # One washed-out view is already proof the held exposure is wrong for
    # the current screen — no streak required (auto's failure mode
    # alternates with content, so a streak may never form). Thrash is
    # bounded by _schedule_retune's single-flight guard, not by counting.
    rig._cam.exposure_tunable = True
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(BLOWN_REPORT, streak=1)

    sched.assert_called_once()


def test_washout_diagnostic_distinguishes_highlights_from_clipping(mocker, rig, per):
    rig._cam.exposure_tunable = True
    sched = mocker.patch.object(per, "_schedule_retune")
    report = QualityReport(
        sharpness=10, median_luma=240, clip_pct=0, highlight_pct=0.94
    )

    per.on_quality_report(report, streak=3)

    sched.assert_called_once_with(
        "washed-out view (0% clipped, 94% highlights, longest warning streak 3)",
        parked_revision=None,
    )


def test_bright_view_after_deferred_tune_schedules_retune(
    mocker, rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    per._last_tune = _deferred()
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(_report(median=120.0), streak=0)

    sched.assert_called_once()


def test_dark_view_after_deferred_tune_keeps_waiting(
    mocker, rig, per: Perception
) -> None:
    # Still no reference — the lock screen is what deferred the tune.
    rig._cam.exposure_tunable = True
    per._last_tune = _deferred()
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(_report(median=5.0), streak=0)

    sched.assert_not_called()


def test_good_view_after_completed_tune_schedules_nothing(
    mocker, rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    per._last_tune = _tune_ok()
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(_report(median=120.0), streak=0)

    sched.assert_not_called()


def test_schedule_retune_runs_tune_on_a_thread_once(
    mocker, rig, per: Perception
) -> None:
    mocker.patch.object(time, "sleep")
    tune = mocker.patch.object(exposure, "converge", return_value=_tune_ok())
    thread = mocker.patch.object(threading, "Thread")

    per.on_quality_report(BLOWN_REPORT, streak=1)
    per.on_quality_report(BLOWN_REPORT, streak=2)

    thread.assert_called_once()
    thread.return_value.start.assert_called_once()
    body = thread.call_args.kwargs["target"]
    body()  # the thread body: runs the tune, then clears the pending flag
    tune.assert_called_once()

    per.on_quality_report(BLOWN_REPORT, streak=3)
    assert thread.call_count == 2


def test_pending_exposure_check_uses_the_latest_parked_preview(
    mocker, rig, per, at_double
):
    rig._assistive_touch = at_double()
    rig.mark_ready()
    rig.cam.exposure_tunable = True
    thread = mocker.patch.object(threading, "Thread")
    mocker.patch.object(time, "sleep")
    tune = mocker.patch.object(per, "tune_now")

    def report(revision):
        per.on_quality_report(BLOWN_REPORT, streak=1, parked_revision=revision)

    first = rig.revision.number
    report(first)
    with rig.locked():
        pass
    report(rig.revision.number)
    report(first)  # A slower reader finishes metering the earlier frame.
    thread.assert_called_once()
    thread.call_args.kwargs["target"]()

    tune.assert_called_once()
    rig.arm.rapid_to.assert_not_called()


@pytest.mark.parametrize(
    "change", ["none", "during_metering", "after_metering", "operation"]
)
def test_preview_tune_requires_the_same_ready_parked_rig(
    mocker, rig, per, at_double, change
):
    rig._assistive_touch = at_double()
    rig.mark_ready()
    rig.cam.exposure_tunable = True
    thread = mocker.patch.object(threading, "Thread")
    mocker.patch.object(time, "sleep")
    tune = mocker.patch.object(per, "tune_now")

    def assess(frame):
        if change == "during_metering":
            rig.unmark_ready()
        return BLOWN_REPORT

    mocker.patch.object(quality, "assess", side_effect=assess)
    per.check_preview_exposure(
        np.zeros((80, 40, 3), np.uint8), parked_revision=rig.revision.number
    )

    if change == "after_metering":
        rig.unmark_ready()
    if change == "operation":
        with rig.locked():
            pass
    before = rig.revision
    thread.call_args.kwargs["target"]()

    rig.arm.rapid_to.assert_not_called()
    if change == "none":
        tune.assert_called_once()
    else:
        tune.assert_not_called()
        assert rig.revision == before
    assert not rig.busy


def test_preview_exposure_failure_leaves_live_view_available(mocker, per):
    mocker.patch.object(quality, "assess", side_effect=RuntimeError("bad meter"))
    schedule = mocker.patch.object(per, "_schedule_retune")

    per.check_preview_exposure(np.zeros((80, 40, 3), np.uint8), parked_revision=0)

    schedule.assert_not_called()


def test_preview_survives_exposure_capability_probe_failure(mocker, rig, per):
    mocker.patch.object(
        type(rig.cam),
        "exposure_tunable",
        new_callable=mocker.PropertyMock,
        create=True,
        side_effect=OSError("camera controls unavailable"),
    )
    assess = mocker.patch.object(quality, "assess")

    per.check_preview_exposure(np.zeros((80, 40, 3), np.uint8), parked_revision=0)

    assess.assert_not_called()


def test_tune_exposure_records_result_for_the_retune_policy(
    mocker, rig, per: Perception
) -> None:
    rig._cam.exposure_tunable = True
    result = _deferred()
    mocker.patch.object(exposure, "converge", return_value=result)

    per.tune_exposure()

    assert per._last_tune is result


def test_tune_now_runs_while_rig_lock_is_held(mocker, rig, per: Perception) -> None:
    # The inline fix runs mid-grab, INSIDE rig.engaged() — unlike
    # tune_exposure it must not try to acquire (that would busy-skip).
    rig._cam.exposure_tunable = True
    conv = mocker.patch.object(exposure, "converge", return_value=_tune_ok())
    rig.acquire()
    try:
        per.tune_now()
    finally:
        rig.release()

    conv.assert_called_once()


@pytest.mark.parametrize("lag_frames", [0, 6, 7])
def test_regression_tune_now_waits_for_buffered_exposure_before_judging_ceiling(
    monkeypatch, rig, per, lag_frames
):
    cam = _DelayedExposureCamera(lag_frames)
    rig._cam = cam
    rig.calibration = Calibration(
        pct_to_grbl=np.eye(2, 3),
        pct_to_cam=np.array([[0.5, 0, 0.25], [0, 0.5, 0.25], [0, 0, 1]]),
        cam_size=(80, 80),
    )
    monkeypatch.setattr(CONFIG.camera, "auto_exposure", False)
    monkeypatch.setattr(CONFIG.camera, "exposure", -6)

    with rig.locked():
        per.tune_now()

    assert per._last_tune.ok is True
    assert per._last_tune.deferred is False
    assert per._last_tune.exposure == cam.exposure == -4
    assert cam.manual_requests == [-6, -5, -4]
    assert cam.auto_requests == 0
    assert cam.waits == [(exposure.SETTLE_FRAMES, 5.0)] * 4


def test_tune_now_stalled_publications_defer_after_one_bounded_wait(rig, per):
    rig.cam.exposure_tunable = True
    rig.cam.wait_frames.return_value = False
    # A usable cached frame must not hide a stalled publication stream.
    rig.cam.rotated_frame.return_value = np.full((80, 80, 3), 128, dtype=np.uint8)

    with rig.locked():
        per.tune_now()

    rig.cam.wait_frames.assert_called_once_with(exposure.SETTLE_FRAMES, timeout=5.0)
    rig.cam.rotated_frame.assert_not_called()
    rig.cam.set_manual_exposure.assert_not_called()
    rig.cam.set_auto_exposure.assert_not_called()
    assert per._last_tune.ok is False
    assert per._last_tune.deferred is True
    assert per._last_tune.median is None


# ---------- focus: no runtime machinery ----------


def _blurry_report() -> QualityReport:
    from physiclaw.core.vision.quality import QualityReport

    return QualityReport(sharpness=20.0, clip_pct=0.0, median_luma=120.0)


def test_blurry_views_schedule_nothing(mocker, rig, per: Perception) -> None:
    # The lens is pinned at the calibrated position (rig.connect_camera);
    # persistent blur means the rig physically changed — recalibrate,
    # never a runtime adjustment.
    rig._cam.exposure_tunable = True
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(_blurry_report(), streak=10)

    sched.assert_not_called()


def test_settle_camera_tunes_under_the_rig_hold_and_releases(
    mocker, rig, per: Perception
) -> None:
    tune = mocker.patch.object(per, "tune_now")

    per.settle_camera()

    tune.assert_called_once()
    rig.acquire()  # released after the settle
    rig.release()


def test_settle_camera_noop_without_camera(mocker, rig, per: Perception) -> None:
    rig._cam = None
    tune = mocker.patch.object(per, "tune_now")

    per.settle_camera()

    tune.assert_not_called()


@pytest.mark.parametrize("failure_stage", ["construct", "start"])
def test_regression_retune_thread_failure_does_not_disable_future_retunes(
    mocker, per, failure_stage
):
    worker = MagicMock()
    failures = {
        "construct": [RuntimeError("thread unavailable"), worker],
        "start": [worker, worker],
    }
    starts = {
        "construct": [None],
        "start": [RuntimeError("thread unavailable"), None],
    }
    worker.start.side_effect = starts[failure_stage]
    thread = mocker.patch.object(
        threading, "Thread", side_effect=failures[failure_stage]
    )

    with pytest.raises(RuntimeError, match="thread unavailable"):
        per.on_quality_report(BLOWN_REPORT, streak=1)
    per.on_quality_report(BLOWN_REPORT, streak=2)

    assert thread.call_count == 2


def _keypad_ocr(mocker, rig, results):
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rig.calibration = Calibration(
        pct_to_cam=np.eye(3), pct_to_grbl=identity, cam_size=(100, 100), cam_rotation=-1
    )
    rig.cam.snapshot.return_value = np.zeros((100, 100, 3), np.uint8)
    reader = MagicMock()
    reader.read.return_value = results
    mocker.patch.object(perception_mod, "OCRReader", return_value=reader)
    return reader


def test_regression_keypad_poll_does_not_start_ocr_after_deadline(mocker, rig, per):
    reader = _keypad_ocr(mocker, rig, [])
    clock = {"now": 0.0}
    mocker.patch.object(time, "monotonic", side_effect=lambda: clock["now"])
    sleeper = mocker.patch.object(
        time,
        "sleep",
        side_effect=lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )

    with rig.locked():
        result = per.wait_for_numpad_digit("1", timeout=0.05)

    assert result is None
    reader.read.assert_called_once()
    rig.cam.snapshot.assert_called_once()
    sleeper.assert_called_once_with(0.05)


def test_regression_keypad_poll_rejects_offscreen_inferred_digit(mocker, rig, per):
    _keypad_ocr(
        mocker,
        rig,
        [
            TextResult("3", (60, 30, 70, 40), 0.9),
            TextResult("5", (10, 40, 20, 50), 0.9),
        ],
    )

    with rig.locked():
        result = per.wait_for_numpad_digit("1", timeout=0)

    assert result is None


def test_settle_camera_skips_when_busy(mocker, rig, per: Perception) -> None:
    tune = mocker.patch.object(per, "tune_now")
    rig.acquire()
    try:
        per.settle_camera()
    finally:
        rig.release()

    tune.assert_not_called()


def test_dark_view_schedules_retune(mocker, rig, per: Perception) -> None:
    # A stale bright-scene exposure crushes a night-dimmed screen to
    # black — dark views must trigger the correction machinery.
    rig._cam.exposure_tunable = True
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(_report(median=5.0), streak=1)

    sched.assert_called_once()


def test_stuck_dark_scene_schedules_nothing_under_the_hold(
    mocker, rig, per: Perception
) -> None:
    # The deferral recorded the scene's darkness — an unchanged scene
    # re-proves nothing (the thrash bound for sessions staring at a
    # sleeping phone).
    from physiclaw.core.hardware import exposure as exposure_mod

    rig._cam.exposure_tunable = True
    per._last_tune = exposure_mod.TuneResult(
        "auto", None, False, "dark", deferred=True, median=7.0
    )
    sched = mocker.patch.object(per, "_schedule_retune")

    per.on_quality_report(_report(median=8.0), streak=5)

    sched.assert_not_called()


def test_tune_crash_records_a_deferred_sentinel(mocker, rig, per: Perception) -> None:
    # Without a recorded result the dark-hold has no state — a flaky
    # camera on a dark scene would re-fire the tune on every view.
    rig._cam.exposure_tunable = True
    mocker.patch.object(exposure, "converge", side_effect=RuntimeError("boom"))
    rig.acquire()
    try:
        per.tune_now()
    finally:
        rig.release()

    assert per._last_tune is not None and per._last_tune.deferred


def test_scheduled_retune_superseded_by_a_fresher_tune(
    mocker, rig, per: Perception
) -> None:
    # An inline fix that lands while the background task waits makes its
    # conclusion fresher than the trigger — re-running the probe would
    # re-learn the same answer seconds later.
    mocker.patch.object(time, "sleep")
    tune = mocker.patch.object(exposure, "converge", return_value=_tune_ok())
    thread = mocker.patch.object(threading, "Thread")

    per.on_quality_report(BLOWN_REPORT, streak=1)
    per.tune_exposure()
    tune.reset_mock()
    thread.call_args.kwargs["target"]()

    tune.assert_not_called()


def test_regression_retune_start_interrupt_keeps_running_worker_reserved(mocker, per):
    import threading

    entered, finish = threading.Event(), threading.Event()
    native_thread = threading.Thread
    workers = []

    def delayed(_seconds):
        entered.set()
        assert finish.wait(WAIT_TIMEOUT)

    def start_then_interrupt(*, target, **kwargs):
        worker = native_thread(target=target, **kwargs)
        workers.append(worker)

        def start():
            worker.start()
            assert entered.wait(WAIT_TIMEOUT)
            raise KeyboardInterrupt("start interrupted")

        return MagicMock(start=start)

    thread = mocker.patch.object(threading, "Thread", side_effect=start_then_interrupt)
    mocker.patch.object(time, "sleep", side_effect=delayed)
    mocker.patch.object(exposure, "converge", return_value=_tune_ok())

    try:
        with pytest.raises(KeyboardInterrupt, match="start interrupted"):
            per.on_quality_report(BLOWN_REPORT, streak=1)
        thread.side_effect = None
        per.on_quality_report(BLOWN_REPORT, streak=2)
    finally:
        finish.set()
        workers[0].join(timeout=WAIT_TIMEOUT)

    thread.assert_called_once()
    assert not workers[0].is_alive()


def test_regression_retune_cancelled_worker_cannot_clear_successor(mocker, per):
    failed = MagicMock()
    failed.start.side_effect = KeyboardInterrupt("start interrupted")
    thread = mocker.patch.object(threading, "Thread", side_effect=[failed, MagicMock()])
    mocker.patch.object(time, "sleep")
    tune = mocker.patch.object(exposure, "converge", return_value=_tune_ok())

    with pytest.raises(KeyboardInterrupt, match="start interrupted"):
        per.on_quality_report(BLOWN_REPORT, streak=1)
    cancelled = thread.call_args.kwargs["target"]
    per.on_quality_report(BLOWN_REPORT, streak=2)
    successor = thread.call_args.kwargs["target"]
    scheduled_before_cancelled_entry = thread.call_count
    cancelled()
    tunes_before_successor = tune.call_count
    per.on_quality_report(BLOWN_REPORT, streak=3)
    successor()

    assert scheduled_before_cancelled_entry == thread.call_count == 2
    assert tunes_before_successor == 0
    tune.assert_called_once()


def test_regression_retune_rechecks_freshness_after_acquiring_rig(mocker, per, rig):
    thread = mocker.patch.object(threading, "Thread")
    mocker.patch.object(time, "sleep")
    tune = mocker.patch.object(exposure, "converge", return_value=_tune_ok())
    acquire = rig.acquire

    def inline_tune_before_acquire_returns(*args, **kwargs):
        acquire(*args, **kwargs)
        per.tune_now()

    mocker.patch.object(rig, "acquire", side_effect=inline_tune_before_acquire_returns)

    per.on_quality_report(BLOWN_REPORT, streak=1)
    thread.call_args.kwargs["target"]()

    tune.assert_called_once()


def test_regression_keypad_capture_crossing_deadline_does_not_start_ocr(
    mocker, rig, per
):
    reader = _keypad_ocr(mocker, rig, [])
    clock = {"now": 0.0}
    frame = rig.cam.snapshot.return_value

    def capture():
        clock["now"] += 0.1
        return frame

    rig.cam.snapshot.side_effect = capture
    mocker.patch.object(time, "monotonic", side_effect=lambda: clock["now"])
    mocker.patch.object(
        time,
        "sleep",
        side_effect=lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )

    with rig.locked():
        result = per.wait_for_numpad_digit("1", timeout=1.15)

    assert result is None
    assert rig.cam.snapshot.call_count == 2
    reader.read.assert_called_once()


def test_keypad_zero_timeout_still_reads_the_current_frame(mocker, rig, per):
    reader = _keypad_ocr(
        mocker,
        rig,
        [
            TextResult("1", (10, 30, 20, 40), 0.9),
            TextResult("5", (40, 40, 50, 50), 0.9),
        ],
    )

    with rig.locked():
        result = per.wait_for_numpad_digit("1", timeout=0)

    assert result == pytest.approx([0.1, 0.3, 0.2, 0.4])
    reader.read.assert_called_once()
