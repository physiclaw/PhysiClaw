"""Tests for `physiclaw.core.orchestration.orchestrator` — the PhysiClaw facade.

Covers composition, the validated gesture dispatch, the lock +
observation bracket, and the tool operations. Rig lifecycle lives in
`test_rig.py`; detectors and the exposure tune in `test_perception.py`.
Hardware doubles come from this directory's conftest.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest

from physiclaw.common.listing import LISTING_HEADER
from physiclaw.core.calibration.transforms import ScreenTransforms
from physiclaw.core.hardware import exposure
from physiclaw.core.hardware.frame_reader import PublishedFrame
from physiclaw.core.orchestration import (
    gestures,
    observation,
    orchestrator,
    perception,
)
from physiclaw.core.orchestration.clipboard import ClipboardSyncError
from physiclaw.core.orchestration.orchestrator import PhysiClaw
from physiclaw.core.orchestration.rig import TOOL_LOCK_WAIT_SECONDS
from physiclaw.core.vision import quality
from physiclaw.core.vision.util import encode_view_jpeg
from tests.timing_helpers import WAIT_TIMEOUT

# ---------- Fixtures ----------


@pytest.fixture
def quality_monitor() -> MagicMock:
    monitor = MagicMock()
    monitor.observe.return_value = None
    return monitor


@pytest.fixture
def pc(at_double, quality_monitor) -> PhysiClaw:
    """Construct PhysiClaw and pre-mock the rig's assistive_touch.
    The post-gesture settle sleep is zeroed so gesture tests stay fast."""
    p = PhysiClaw()
    p.rig._assistive_touch = at_double()
    p._observer.GESTURE_SETTLE_SECONDS = 0
    # Flat synthetic frames cannot confirm focus. Disable their retry and
    # low-detail warning here. Camera tests enable these checks explicitly.
    p._observer.GRAB_BLUR_THRESHOLD = 0
    p._observer._quality = quality_monitor
    return p


@pytest.fixture
def tilted_arm(pc: PhysiClaw, wire_rig):
    transforms = ScreenTransforms(
        np.array([[70.0, -8.0, 10.0], [4.0, 150.0, 20.0]]),
        np.array([[0.4, 0.0, 0.3], [0.0, 0.8, 0.1], [0, 0, 1]]),
        (640, 480),
    )
    arm, camera = wire_rig(pc.rig, transforms=transforms)
    camera.snapshot.return_value = None
    return arm


# ---------- Composition ----------


def test_init_composes_rig_perception_and_observer() -> None:
    p = PhysiClaw()

    assert p.perception._rig is p.rig
    assert p._observer is not None
    assert p._validator is not None
    assert p._clipboard is not None


def test_shutdown_delegates_to_rig(mocker, pc: PhysiClaw) -> None:
    spy = mocker.patch.object(pc.rig, "shutdown")

    pc.shutdown()

    spy.assert_called_once_with()


def test_become_ready_settles_camera_before_flipping_ready(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    """The agent polls `ready` and peeks immediately — the flip must not
    be observable before the camera settle has run."""
    wire_rig(pc.rig)
    order: list[str] = []
    mocker.patch.object(
        pc.perception, "tune_now", side_effect=lambda: order.append("settle")
    )
    mocker.patch.object(pc.rig, "mark_ready", side_effect=lambda: order.append("ready"))

    pc.become_ready()

    assert order == ["settle", "ready"]


def test_validator_reads_current_rig_state(pc: PhysiClaw) -> None:
    # The validator holds accessor lambdas, not objects — replacing the
    # rig's AssistiveTouch after construction must be visible to it.
    replacement = MagicMock()
    pc.rig._assistive_touch = replacement

    assert pc._validator._assistive_touch() is replacement


def test_regression_busy_ready_request_does_not_mark_unsettled_camera_ready(
    mocker, pc, wire_rig
):
    wire_rig(pc.rig)
    mocker.patch.object(orchestrator, "TOOL_LOCK_WAIT_SECONDS", 0)
    tune = mocker.patch.object(exposure, "converge")

    with pc.rig.locked():
        ready = pc.become_ready()

    assert ready is False
    assert not pc.rig.ready
    tune.assert_not_called()


def test_regression_reconnect_after_settle_does_not_inherit_ready(
    mocker, pc, wire_rig, cam_double
):
    from physiclaw.core.orchestration import rig as rig_module

    wire_rig(pc.rig)
    replacement = cam_double()
    mocker.patch.object(rig_module, "Camera", return_value=replacement)
    mocker.patch.object(exposure, "converge")
    release = pc.rig.release
    reconnected = False

    def release_then_reconnect():
        nonlocal reconnected
        release()
        if not reconnected:
            reconnected = True
            with pc.rig.locked():
                pc.rig.connect_camera(1)

    mocker.patch.object(pc.rig, "release", side_effect=release_then_reconnect)

    pc.become_ready()

    assert pc.rig.cam is replacement
    assert not pc.rig.ready


def test_become_ready_repeated_request_skips_completed_tune(mocker, pc, wire_rig):
    wire_rig(pc.rig)
    pc.rig.mark_ready()
    tune = mocker.patch.object(exposure, "converge")

    ready = pc.become_ready()

    assert ready is True
    assert pc.rig.ready
    tune.assert_not_called()


def test_become_ready_park_failure_withholds_readiness_and_releases_lock(
    mocker, pc, wire_rig, caplog
):
    wire_rig(pc.rig)
    mocker.patch.object(pc.rig, "park", side_effect=OSError("serial disconnected"))
    tune = mocker.patch.object(pc.perception, "tune_now")

    ready = pc.become_ready()

    assert ready is False
    assert not pc.rig.ready
    assert "Arm could not park" in caplog.text
    tune.assert_not_called()
    with pc.rig.locked():
        pc.rig.assert_locked()


def test_become_ready_camera_tuning_failure_preserves_readiness(mocker, pc, wire_rig):
    wire_rig(pc.rig)
    mocker.patch.object(pc.perception, "tune_now", side_effect=OSError("camera busy"))

    assert pc.become_ready()
    assert pc.rig.ready


def test_become_ready_concurrent_requests_share_one_completed_tune(
    mocker, pc, wire_rig
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    wire_rig(pc.rig)
    tuning, finish, waiting = threading.Event(), threading.Event(), threading.Event()
    acquire = pc.rig.acquire

    def converge(*args, **kwargs):
        pc.rig.assert_locked()
        assert not pc.rig.ready
        tuning.set()
        assert finish.wait(WAIT_TIMEOUT)
        return exposure.TuneResult("auto", None, True, "settled")

    def wait_for_lock(wait_seconds=0, **kwargs):
        waiting.set()
        return acquire(wait_seconds=wait_seconds, **kwargs)

    tune = mocker.patch.object(exposure, "converge", side_effect=converge)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(pc.become_ready)
        try:
            assert tuning.wait(WAIT_TIMEOUT)
            mocker.patch.object(pc.rig, "acquire", side_effect=wait_for_lock)
            second = pool.submit(pc.become_ready)
            assert waiting.wait(WAIT_TIMEOUT)
        finally:
            finish.set()
        results = (
            first.result(timeout=WAIT_TIMEOUT),
            second.result(timeout=WAIT_TIMEOUT),
        )

    assert results == (True, True)
    assert pc.rig.ready
    tune.assert_called_once()


def test_become_ready_reports_false_after_shutdown(pc):
    pc.shutdown()

    ready = pc.become_ready()

    assert ready is False


def test_become_ready_without_hardware_does_not_settle_or_mark_ready(mocker, pc):
    tune = mocker.patch.object(pc.perception, "tune_now")

    ready = pc.become_ready()

    assert ready is False
    assert pc.rig._ready is False
    tune.assert_not_called()


def test_regression_unpinned_arm_cannot_become_ready(mocker, pc, wire_rig):
    wire_rig(pc.rig)
    pc.rig.calibration.pct_to_grbl = np.array([[60, 0, -30], [0, 120, -60]])
    pc.rig._origin_pinned = False
    tune = mocker.patch.object(pc.perception, "tune_now")

    ready = pc.become_ready()

    assert ready is False
    assert pc.rig._ready is False
    tune.assert_not_called()
    pc.rig.arm.rapid_to.assert_not_called()


def test_become_ready_requires_verified_shortcuts(mocker, pc, wire_rig):
    wire_rig(pc.rig)
    pc.rig.calibration.assistive_touch_verified = False
    tune = mocker.patch.object(pc.perception, "tune_now")

    assert pc.rig.hardware_ready
    assert "assistive_touch" not in pc.rig.status()["steps"]
    assert not pc.become_ready()
    tune.assert_not_called()


def test_become_ready_after_origin_restore_settles_once(mocker, pc, wire_rig):
    wire_rig(pc.rig)
    pc.rig.calibration.pct_to_grbl = np.array([[60, 0, -30], [0, 120, -60]])
    pc.rig._origin_pinned = False
    tune = mocker.patch.object(pc.perception, "tune_now")
    pc.become_ready()

    with pc.rig.locked():
        pc.rig.restore_park_origin()
    ready = pc.become_ready()

    assert ready is True
    tune.assert_called_once_with()


# ---------- AT guards ----------


def test_tap_blocked_when_target_overlaps_assistive_touch(
    pc: PhysiClaw, wire_rig
) -> None:
    # Guard unit tests live in test_gestures.py — this pins the wiring:
    # dispatch consults the validator before moving the arm.
    arm, _ = wire_rig(pc.rig)
    assert isinstance(pc.rig._assistive_touch.overlaps_at, Mock)
    pc.rig._assistive_touch.overlaps_at.return_value = True

    with pytest.raises(ValueError, match="overlaps AssistiveTouch"):
        pc.tap([0.0, 0.0, 0.1, 0.1])

    arm.tap.assert_not_called()


def test_swipe_blocked_when_crossing_assistive_touch(pc: PhysiClaw, wire_rig) -> None:
    arm, _ = wire_rig(pc.rig)
    assert isinstance(pc.rig._assistive_touch.swipe_crosses_at, Mock)
    pc.rig._assistive_touch.swipe_crosses_at.return_value = True

    with pytest.raises(ValueError, match="crosses AssistiveTouch"):
        pc.swipe([0.0, 0.0, 0.1, 0.1], "up")

    arm.swipe_to.assert_not_called()


# ---------- peek ----------


def _wire_peek(mocker, pc, wire_rig, *, listing: str = "ok", sharpness=200.0):
    """Stub peek's whole pipeline: hardware, pass-through crop, sharpness,
    detection (returning `listing`), and JPEG encode. `sharpness` is a
    single score, or a list consumed one grab at a time (blur-retry
    tests). Returns the sleep and snapshot spies."""
    _, camera = wire_rig(pc.rig)
    camera.snapshot.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    mocker.patch.object(
        perception, "rectify_phone_screen", side_effect=lambda frame, *_: frame
    )

    def _report(score: float):
        # peek's retry decision reads a full QualityReport now; only
        # sharpness matters to these tests (clip 0 = never blown).
        return quality.QualityReport(sharpness=score, clip_pct=0.0, median_luma=100.0)

    if isinstance(sharpness, list):
        blur_values = iter(sharpness)
        mocker.patch.object(
            quality,
            "assess",
            side_effect=lambda *_: _report(next(blur_values)),
        )
    else:
        mocker.patch.object(
            quality,
            "assess",
            return_value=_report(sharpness),
        )
    sleep_spy = mocker.patch.object(time, "sleep")
    mocker.patch.object(
        pc.perception, "detect", side_effect=lambda frame, kinds: (listing, frame)
    )
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"JPG")
    return sleep_spy, camera.snapshot


def test_peek_retries_on_blurry_frame(mocker, pc: PhysiClaw, wire_rig) -> None:
    _, snapshot = _wire_peek(mocker, pc, wire_rig, sharpness=[10.0, 100.0])

    view = pc.peek()

    assert view.jpeg == b"JPG"
    assert view.listing == "ok"
    # Snapshot called twice (initial + retry after blur).
    assert snapshot.call_count == 2


def test_peek_does_not_retry_on_sharp_frame(mocker, pc: PhysiClaw, wire_rig) -> None:
    sleep_spy, snapshot = _wire_peek(mocker, pc, wire_rig)

    pc.peek()

    sleep_spy.assert_not_called()
    assert snapshot.call_count == 1


def test_tilted_camera_raw_pixels_and_listed_box_reach_the_same_tap(
    mocker, pc, wire_rig, monkeypatch
):
    from physiclaw.common.config import CONFIG
    from physiclaw.common.listing import decode_elements
    from physiclaw.core.vision.icon_detect import Element
    from physiclaw.core.vision.ocr import TextResult
    from physiclaw.core.vision.util import decode_image

    # Camera mapping from the Books/Files report in PR #13.
    mapping = np.array(
        [[0.445945, 0.305164, 0.095740], [-0.080201, 0.546014, 0.268400], [0, 0, 1]]
    )
    transforms = ScreenTransforms(
        np.array([[60.0, 0.0, 0.0], [0.0, 150.0, 0.0]]), mapping, (1080, 1920)
    )
    wire_rig(pc.rig, transforms=transforms)
    pc.rig.calibration.screenshot_size = (460, 1000)
    monkeypatch.setattr(CONFIG.compact, "max_image_edge_px", 500)
    pc._observer.PEEK_BLUR_THRESHOLD = 0
    target = (0.385, 0.283)
    camera = np.full((1920, 1080, 3), 90, dtype=np.uint8)
    cv2.circle(camera, transforms.pct_to_cam_pixel(*target), 16, (250, 250, 250), -1)
    pc.rig._cam.snapshot.return_value = camera
    pc.rig._cam.preview_with_time.return_value = PublishedFrame(camera, 100.0)

    def locate_marker(frame, **kwargs):
        x, y, w, h = cv2.boundingRect(
            cv2.inRange(frame, (190, 190, 190), (255, 255, 255))
        )
        return [Element((x, y, x + w, y + h), 0.99)]

    icon = mocker.patch.object(pc.perception, "icon_detector")
    icon.return_value.detect.side_effect = locate_marker
    ocr = mocker.patch.object(pc.perception, "ocr_reader")
    ocr.return_value.read.side_effect = lambda frame: [
        TextResult("Books", locate_marker(frame)[0].bbox, 0.9)
    ]
    # A plain frame uses the same coordinates, even during a gesture.
    with pc.rig.locked(read_only=True):
        plain = pc.frame()
    assert not pc.rig._arm.method_calls
    pc.rig._cam.snapshot.assert_not_called()
    pc.enabled_detectors = ()
    raw = pc.peek()
    assert raw.jpeg == plain
    image = decode_image(raw.jpeg)
    assert raw.listing == LISTING_HEADER
    assert image.shape[:2] == (500, 230)
    x1, y1, x2, y2 = locate_marker(image)[0].bbox
    h, w = image.shape[:2]
    assert ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h)) == pytest.approx(
        target, abs=0.0045
    )
    icon.assert_not_called()
    ocr.assert_not_called()
    icon.return_value.detect.assert_not_called()
    ocr.return_value.read.assert_not_called()

    pc.enabled_detectors = ("text",)
    text = pc.peek()
    (label,) = decode_elements(text.listing)
    assert (label.kind, label.label) == ("text", "Books")
    assert text.jpeg == raw.jpeg
    ocr.assert_called_once()
    icon.assert_not_called()
    ocr.return_value.read.assert_called_once()
    icon.return_value.detect.assert_not_called()

    pc.enabled_detectors = ("icon",)
    icons = pc.peek()
    (element,) = decode_elements(icons.listing)
    assert element.kind == "icon" and icons.detect == ("icon",)
    assert icons.jpeg != raw.jpeg
    icon.assert_called_once()
    ocr.assert_called_once()
    icon.return_value.detect.assert_called_once()
    ocr.return_value.read.assert_called_once()

    box = element.bbox
    assert box == label.bbox
    assert transforms.bbox_center_pct(box) == pytest.approx(target, abs=0.0045)
    # Record the arm position at contact. The post-gesture capture parks it again.
    contacts = []
    arm = pc.rig._arm
    arm.tap.side_effect = lambda: contacts.append(arm.rapid_to.call_args.args)
    pc.enabled_detectors = ()
    result = pc.tap(list(box))
    assert contacts == [pytest.approx(transforms.pct_to_grbl_mm(*target), abs=0.65)]
    assert result.jpeg == raw.jpeg and result.listing == LISTING_HEADER
    assert "screen: no visible change" in result.text
    icon.assert_called_once()
    ocr.assert_called_once()


@pytest.mark.parametrize("observe", ["peek", "frame", "none"])
def test_unlock_without_ocr_fails_before_moving(pc, wire_rig, observe):
    wire_rig(pc.rig)
    pc.enabled_detectors = ("icon",)
    with pytest.raises(RuntimeError, match="unlock_phone requires OCR"):
        pc.unlock_phone(observe=observe)
    assert not pc.rig._arm.method_calls
    pc.rig._cam.snapshot.assert_not_called()


def test_unlock_uses_keypad_and_returns_a_view_with_only_ocr_enabled(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    arm, _ = wire_rig(pc.rig)
    pc.enabled_detectors = ("text",)
    frame = np.full((200, 100, 3), 128, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [frame, frame])
    mocker.patch.object(time, "sleep")
    mocker.patch.object(pc.perception, "ocr_reader")
    find_digit = mocker.patch.object(
        pc.perception, "wait_for_numpad_digit", return_value=[0.1, 0.2, 0.3, 0.4]
    )

    result = pc.unlock_phone()

    find_digit.assert_called_once_with("1")
    assert arm.tap.call_count == 1 + len(gestures.UNLOCK_PASSCODE)
    assert result.text.startswith("Passcode entered")
    assert result.detect == ("text",)
    assert result.jpeg == b"VIEW_JPG"


def test_screenshot_raises_on_timeout(pc: PhysiClaw, wire_rig, bridge_double) -> None:
    wire_rig(pc.rig)
    bridge = bridge_double()
    bridge.connectivity_hint.return_value = None  # phone still polling
    pc.rig.attach_bridge(bridge)
    assert isinstance(pc.rig._assistive_touch.take_screenshot, Mock)
    pc.rig._assistive_touch.take_screenshot.return_value = None

    with pytest.raises(TimeoutError, match="check the iOS Shortcut"):
        pc.screenshot()

    assert pc.rig.transforms is not None
    pc.rig._assistive_touch.take_screenshot.assert_called_once_with(
        pc.rig._arm, bridge, pc.rig.transforms.pct_to_grbl, timeout=5.0
    )


def test_screenshot_timeout_carries_connectivity_hint(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    wire_rig(pc.rig)
    bridge = bridge_double()
    bridge.connectivity_hint.return_value = (
        "the phone may be off Wi-Fi or on a different Wi-Fi network than this computer"
    )
    pc.rig.attach_bridge(bridge)
    assert isinstance(pc.rig._assistive_touch.take_screenshot, Mock)
    pc.rig._assistive_touch.take_screenshot.return_value = None

    with pytest.raises(TimeoutError, match="may be off Wi-Fi"):
        pc.screenshot()


def test_screenshot_encodes_phone_pixels_without_detectors(
    mocker, pc, wire_rig, bridge_double
):
    from physiclaw.core.vision.util import decode_image

    wire_rig(pc.rig)
    pc.rig.attach_bridge(bridge_double())
    pc.enabled_detectors = ()
    phone = np.full((20, 10, 3), 127, dtype=np.uint8)
    ok, png = cv2.imencode(".png", phone)
    assert ok
    pc.rig._assistive_touch.take_screenshot.return_value = png.tobytes()
    detect = mocker.spy(pc.perception, "detect")

    jpeg, listing = pc.screenshot()

    assert listing == LISTING_HEADER
    np.testing.assert_array_equal(decode_image(jpeg), phone)
    detect.assert_not_called()


def test_screenshot_decodes_and_detects(
    mocker, pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    wire_rig(pc.rig)
    pc.perception._ocr_reader = MagicMock()
    pc.perception._icon_detector = MagicMock()
    pc.rig.attach_bridge(bridge_double())
    assert isinstance(pc.rig._assistive_touch.take_screenshot, Mock)
    pc.rig._assistive_touch.take_screenshot.return_value = b"PNG"
    mocker.patch.object(orchestrator, "decode_image", return_value=np.zeros((4, 4, 3)))
    mocker.patch.object(
        perception,
        "detect_ui_elements",
        return_value=([], np.zeros((4, 4, 3), dtype=np.uint8)),
    )
    mocker.patch.object(perception, "format_elements", return_value="L")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"JPG")

    jpg, listing = pc.screenshot()

    assert jpg == b"JPG"
    assert listing == "L"


# ---------- public gestures ----------


def test_tap_validates_and_dispatches(pc: PhysiClaw, wire_rig) -> None:
    arm, _ = wire_rig(pc.rig)

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert "Tapped" in out.text
    arm.tap.assert_called_once()


def test_double_tap_validates_and_dispatches(pc: PhysiClaw, wire_rig) -> None:
    arm, _ = wire_rig(pc.rig)

    out = pc.double_tap([0.1, 0.1, 0.2, 0.2])

    assert "Double tapped" in out.text
    arm.double_tap.assert_called_once()


def test_long_press_validates_and_dispatches(pc: PhysiClaw, wire_rig) -> None:
    arm, _ = wire_rig(pc.rig)

    out = pc.long_press([0.1, 0.1, 0.2, 0.2])

    assert "Long pressed" in out.text
    arm.long_press.assert_called_once()


def test_swipe_rejects_out_of_range_args(pc: PhysiClaw) -> None:
    # Range-check unit tests live in test_gestures.py — this pins the
    # wiring: the public path validates before touching hardware.
    with pytest.raises(ValueError, match="direction must be"):
        pc.swipe([0.1, 0.1, 0.2, 0.2], "diagonal")  # type: ignore[arg-type]  # Exercise invalid gesture input.


def test_swipe_follows_the_tilted_screen_axes(pc: PhysiClaw, tilted_arm) -> None:
    out = pc.swipe([0.1, 0.1, 0.2, 0.2], "up", "m", "fast")

    assert "Swiped up m" in out.text
    # The upward swipe spans (0.15, 0.15) to (0.15, 0) on the phone.
    tilted_arm.rapid_to.assert_any_call(pytest.approx(19.3), pytest.approx(43.1))
    tilted_arm.swipe_to.assert_called_once()
    assert tilted_arm.swipe_to.call_args.args[:2] == pytest.approx((20.5, 20.6))


# ---------- send_to_clipboard ----------


def _wire_failing_bridge(pc, wire_rig, bridge_double):
    """Wire hardware + a bridge whose clipboard sync never confirms."""
    wire_rig(pc.rig)
    bridge = bridge_double()
    bridge.wait_clipboard.return_value = False
    # No late fetch either — the expiry finds the text unfetched.
    bridge.expire_text.return_value = False
    pc.rig.attach_bridge(bridge)
    return bridge


def test_send_to_clipboard_happy_path(pc: PhysiClaw, wire_rig, bridge_double) -> None:
    wire_rig(pc.rig)
    bridge = bridge_double()
    bridge.wait_clipboard.return_value = True
    pc.rig.attach_bridge(bridge)

    out = pc.send_to_clipboard("hello world")

    # Length, not the text itself: the echoed content would join the
    # verdict-scanned action text on the sequence path (see
    # _send_to_clipboard docstring).
    assert "Copied 11 chars" in out
    assert "hello world" not in out
    bridge.send_text.assert_called_once_with("hello world")
    assert isinstance(pc.rig._assistive_touch.long_press, Mock)
    pc.rig._assistive_touch.long_press.assert_called_once()


def test_send_to_clipboard_unconfirmed_raises(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    # Raise, not return: a returned message once let `sequence` mark the
    # step "ok" and paste+send the phone's STALE clipboard into an IM.
    bridge = _wire_failing_bridge(pc, wire_rig, bridge_double)

    with pytest.raises(ClipboardSyncError, match="do NOT paste"):
        pc.send_to_clipboard("x")

    bridge.wait_clipboard.assert_called_once_with(timeout=pc._clipboard.CONFIRM_SECONDS)


def test_send_to_clipboard_miss_message_carries_connectivity_hint(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    bridge = _wire_failing_bridge(pc, wire_rig, bridge_double)
    bridge.connectivity_hint.return_value = (
        "the phone may be off Wi-Fi or on a different Wi-Fi network than this computer"
    )

    with pytest.raises(ClipboardSyncError, match="may be off Wi-Fi"):
        pc.send_to_clipboard("x")


def test_send_to_clipboard_miss_expires_queued_text(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    # A LATE Shortcut run must not fetch the text after we've told the
    # agent "the phone clipboard still holds the previous content" —
    # expiry is atomic with the fetch (BridgeState.expire_text), not a
    # separate clear_text() a fetch could race.
    bridge = _wire_failing_bridge(pc, wire_rig, bridge_double)

    with pytest.raises(ClipboardSyncError):
        pc.send_to_clipboard("x")

    bridge.expire_text.assert_called_once()


def test_send_to_clipboard_late_fetch_counts_as_success(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    # The Shortcut fetched the text after wait_clipboard timed out but
    # before the expiry — the phone HAS the text, so no error.
    bridge = _wire_failing_bridge(pc, wire_rig, bridge_double)
    bridge.expire_text.return_value = True

    assert "Copied" in pc.send_to_clipboard("x")


def test_send_to_clipboard_success_resets_miss_counter(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    # Escalation/decay/timeout policy is unit-tested in test_clipboard.py —
    # this pins the wiring: a miss is recorded, a confirmed sync resets it,
    # and the state's window reaches wait_clipboard on every call.
    wire_rig(pc.rig)
    bridge = bridge_double()
    bridge.wait_clipboard.side_effect = [False, True, False]
    bridge.expire_text.return_value = False  # misses stay misses
    pc.rig.attach_bridge(bridge)

    with pytest.raises(ClipboardSyncError):
        pc.send_to_clipboard("x")
    assert "Copied" in pc.send_to_clipboard("x")
    # Post-reset miss is #1 again: full window, no escalation text.
    with pytest.raises(ClipboardSyncError) as e:
        pc.send_to_clipboard("x")

    assert "Miss #" not in str(e.value)
    assert bridge.wait_clipboard.call_args_list[2].kwargs["timeout"] == (
        pc._clipboard.CONFIRM_SECONDS
    )


# ---------- _run_step / sequence ----------


def test_run_step_dispatches_each_tool(pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)

    with pc.rig.engaged():
        assert "Tapped" in pc._run_step("tap", [0.1, 0.1, 0.2, 0.2])
        assert "Double tapped" in pc._run_step("double_tap", [0.1, 0.1, 0.2, 0.2])
        assert "Long pressed" in pc._run_step("long_press", [0.1, 0.1, 0.2, 0.2])


def test_run_step_swipe_happy_path(pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)

    with pc.rig.engaged():
        out = pc._run_step(
            "swipe",
            {
                "bbox": [0.1, 0.1, 0.2, 0.2],
                "direction": "up",
            },
        )

    assert "Swiped up m" in out


def test_run_step_send_to_clipboard_dispatches(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    wire_rig(pc.rig)
    bridge = bridge_double()
    bridge.wait_clipboard.return_value = True
    pc.rig.attach_bridge(bridge)

    with pc.rig.engaged():
        out = pc._run_step("send_to_clipboard", "hi")

    assert "Copied 2 chars" in out


def test_run_step_unknown_tool_raises(pc: PhysiClaw) -> None:
    # Parse-error unit tests live in test_gestures.py — this pins the
    # wiring: validator errors surface from `_run_step` (and so abort a
    # `sequence` step).
    with pytest.raises(ValueError, match="not allowed in sequence"):
        pc._run_step("delete_app", "anything")


def test_sequence_runs_steps_in_order(pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)

    out = pc.sequence(
        [
            {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]},
            {"tool_name": "double_tap", "arg": [0.3, 0.3, 0.4, 0.4]},
        ]
    )

    lines = out.text.splitlines()
    assert lines[0].startswith("1 tap ok")
    assert lines[1].startswith("2 double_tap ok")


@pytest.mark.parametrize("length", [0, 10_001])
def test_sequence_enforces_the_clipboard_limit_before_pasting(
    pc, wire_rig, mocker, length
):
    arm, _ = wire_rig(pc.rig)
    sync = mocker.patch.object(pc.rig, "sync_clipboard")
    tap = {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]}
    copy = {"tool_name": "send_to_clipboard", "arg": "x" * length}

    result = pc.sequence([tap, copy, tap], observe="none")

    assert "1 tap ok" in result.text
    assert "2 send_to_clipboard FAIL" in result.text
    arm.tap.assert_called_once()
    sync.assert_not_called()


def test_sequence_stops_on_first_failure(pc: PhysiClaw, wire_rig) -> None:
    arm, _ = wire_rig(pc.rig)
    arm.tap.side_effect = [None, RuntimeError("arm jammed")]

    out = pc.sequence(
        [
            {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]},
            {"tool_name": "tap", "arg": [0.3, 0.3, 0.4, 0.4]},
            {"tool_name": "tap", "arg": [0.5, 0.5, 0.6, 0.6]},
        ]
    )

    lines = out.text.splitlines()
    assert lines[0].startswith("1 tap ok")
    assert lines[1].startswith("2 tap FAIL")
    assert len(lines) == 2  # third step skipped


@pytest.mark.parametrize(
    "tool",
    [
        "bad tool",
        "",
        "tap\nforged",
        "tap\rforged",
        None,
        ["bad", "tool"],
        {"bad": "tool"},
    ],
)
def test_malformed_sequence_names_remain_detectable_failures(pc, wire_rig, tool):
    from physiclaw.common.verdict import failure_line

    wire_rig(pc.rig)
    out = pc.sequence(
        [
            {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]},
            {"tool_name": tool},
            {"tool_name": "tap", "arg": [0.3, 0.3, 0.4, 0.4]},
        ]
    )

    failure = failure_line("sequence", out.text)
    assert failure is not None and failure.startswith("2 ? FAIL (")
    pc.rig._arm.tap.assert_called_once()


def test_sequence_step_missing_tool_name_fails_that_step_only(
    pc: PhysiClaw, wire_rig
) -> None:
    # The schema is only list[dict] — a step without "tool_name" must
    # surface as a per-step FAIL line (keeping prior steps' ok lines and
    # the fused view), not a bare KeyError that discards the whole
    # batch's report.
    arm, _ = wire_rig(pc.rig)

    out = pc.sequence(
        [
            {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]},
            {"arg": [0.3, 0.3, 0.4, 0.4]},
        ]
    )

    lines = out.text.splitlines()
    assert lines[0].startswith("1 tap ok")
    assert lines[1].startswith("2 ? FAIL")
    assert "tool_name" in lines[1]
    arm.tap.assert_called_once()  # step 1 ran; the batch stopped


def test_sequence_non_dict_step_fails_that_step_only(pc: PhysiClaw, wire_rig) -> None:
    # Same contract for outright junk: a non-dict step is a per-step
    # FAIL line, never an escaping TypeError.
    wire_rig(pc.rig)

    out = pc.sequence([{"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]}, "junk"])  # type: ignore[list-item]  # Exercise invalid gesture input.

    lines = out.text.splitlines()
    assert lines[0].startswith("1 tap ok")
    assert lines[1].startswith("2 ? FAIL")


def test_sequence_aborts_before_paste_on_unconfirmed_clipboard(
    pc: PhysiClaw, wire_rig, bridge_double
) -> None:
    # The 18:36 incident shape: [send_to_clipboard, long_press, tap Paste,
    # tap Send]. An unconfirmed sync must kill the batch so the stale
    # clipboard is never pasted and sent.
    _wire_failing_bridge(pc, wire_rig, bridge_double)

    out = pc.sequence(
        [
            {"tool_name": "send_to_clipboard", "arg": "新消息"},
            {"tool_name": "long_press", "arg": [0.1, 0.9, 0.7, 0.95]},
            {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]},
        ]
    )

    lines = out.text.splitlines()
    assert lines[0].startswith("1 send_to_clipboard FAIL")
    assert "do NOT paste" in lines[0]
    assert len(lines) == 1  # long_press + tap never ran
    assert pc.rig._arm is not None
    assert isinstance(pc.rig._arm.tap, Mock)
    pc.rig._arm.tap.assert_not_called()
    assert isinstance(pc.rig._arm.long_press, Mock)
    pc.rig._arm.long_press.assert_not_called()


# ---------- screen-change verdict ----------


def _wire_verdict_frames(mocker, pc: PhysiClaw, frames: list[np.ndarray]) -> Mock:
    """Route the observer's grabs through controlled frames — first call
    returns frames[0] (before), second frames[1] (after). Detection on
    the after-frame is stubbed so tests don't need the ONNX model."""
    assert pc.rig._cam is not None
    assert isinstance(pc.rig._cam.snapshot, Mock)
    pc.rig._cam.snapshot.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    mocker.patch.object(perception, "rectify_phone_screen", side_effect=frames)
    mocker.patch.object(pc.perception, "detect", return_value=("LISTING", MagicMock()))
    encode = Mock(return_value=b"VIEW_JPG")
    mocker.patch.object(observation, "encode_view_jpeg", encode)
    return encode


def test_tap_appends_changed_verdict(mocker, pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [before, after])

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.text.endswith("| screen: changed")


def test_tap_appends_unchanged_verdict(mocker, pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)
    frame = np.full((200, 100, 3), 128, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [frame, frame.copy()])

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.text.endswith("| screen: no visible change")


def test_tap_unmarked_when_camera_fails(mocker, pc: PhysiClaw, wire_rig) -> None:
    # Fail open: no frames → no marker, gesture result intact.
    arm, camera = wire_rig(pc.rig)
    camera.snapshot.return_value = None

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.text == "Tapped at bbox [0.1, 0.1, 0.2, 0.2]"
    assert out.jpeg is None and out.listing is None
    arm.tap.assert_called_once()


def test_sequence_appends_whole_batch_verdict(mocker, pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [before, after])

    out = pc.sequence([{"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]}])

    assert out.text.splitlines()[0].startswith("1 tap ok")
    assert out.text.endswith("| screen: changed")


def test_go_back_unchanged_verdict_signals_no_pop(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    wire_rig(pc.rig)
    frame = np.full((200, 100, 3), 128, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [frame, frame.copy()])

    out = pc.go_back()

    assert out.text.endswith("| screen: no visible change")


def test_grab_screen_wiring_retries_through_orchestrator(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    # A low-detail crop triggers a second capture through the rig and perception.
    _, camera = wire_rig(pc.rig)
    pc._observer.GRAB_BLUR_THRESHOLD = 50.0
    camera.snapshot.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 255, size=(200, 100, 3), dtype=np.uint8)
    flat = np.full((200, 100, 3), 128, dtype=np.uint8)
    rectify = mocker.patch.object(
        perception, "rectify_phone_screen", side_effect=[flat, sharp]
    )
    mocker.patch.object(time, "sleep")

    g = pc._observer.grab_screen()

    assert g.frame is sharp
    assert g.sharp is True
    assert rectify.call_count == 2


def test_low_detail_withholds_verdict_but_keeps_view(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    # Neither crop confirms focus, so each needs a retry.
    _wire_verdict_frames(mocker, pc, [before, before, after, after])
    pc._observer.GRAB_BLUR_THRESHOLD = float("inf")
    mocker.patch.object(time, "sleep")

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.text == "Tapped at bbox [0.1, 0.1, 0.2, 0.2]"  # unmarked
    assert out.jpeg == b"VIEW_JPG"
    assert out.listing == "LISTING"


# ---------- fused post-gesture view ----------


def test_action_guard_preserves_default_observation(mocker, pc, wire_rig):
    arm, _ = wire_rig(pc.rig)
    frame = np.full((200, 100, 3), 128, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [frame, frame])

    def check():
        pc.rig.assert_locked()
        assert not arm.method_calls

    guard = Mock(side_effect=check)
    with pc.action_guard(check=guard):
        out = pc.tap([0.1, 0.1, 0.2, 0.2])

    guard.assert_called_once_with()
    assert out.jpeg == b"VIEW_JPG" and out.listing == "LISTING"
    assert "screen: no visible change" in out.text


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("tap", ([0.1, 0.1, 0.2, 0.2],)),
        ("double_tap", ([0.1, 0.1, 0.2, 0.2],)),
        ("long_press", ([0.1, 0.1, 0.2, 0.2],)),
        ("swipe", ([0.1, 0.1, 0.2, 0.2], "up")),
        ("go_back", ()),
        ("home_screen", ()),
        ("force_quit", ()),
        ("sequence", ([{"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]}] * 2,)),
    ],
)
def test_action_only_skips_all_observation_work(mocker, pc, wire_rig, tool, args):
    arm, camera = wire_rig(pc.rig)
    acquire = mocker.spy(pc.rig, "acquire")
    park = mocker.spy(pc.rig, "park")
    observe = mocker.spy(pc._observer, "with_view")
    sleep = mocker.patch.object(time, "sleep")

    out = getattr(pc, tool)(*args, observe="none")

    assert out.text and "screen:" not in out.text
    assert out.jpeg is out.listing is out.observed_after is None
    assert out.detect == ()
    assert arm.rapid_to.call_count > 2 and park.call_count == 2
    assert not camera.method_calls
    observe.assert_not_called()
    sleep.assert_not_called()
    acquire.assert_called_once()
    assert acquire.call_args.args == (TOOL_LOCK_WAIT_SECONDS,)


def test_plain_frame_uses_one_new_publication_after_the_final_park(
    mocker, pc, wire_rig
):
    arm, camera = wire_rig(pc.rig)
    pixels = np.full((80, 40, 3), 128, dtype=np.uint8)
    park = mocker.spy(pc.rig, "park")
    detect = mocker.patch.object(pc.perception, "detect")
    assess = mocker.patch.object(quality, "assess")
    sleep = mocker.patch.object(time, "sleep")
    mocker.patch.object(perception, "rectify_phone_screen", return_value=pixels)

    def publish(*, next_timeout, previous_at):
        assert previous_at is None
        assert 0 < next_timeout <= 1
        assert not pc.rig.busy and park.call_count == 2
        assert arm.tap.call_count == 2
        return PublishedFrame(pixels, time.time())

    camera.preview_with_time.side_effect = publish
    steps = [{"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]}] * 2

    out = pc.sequence(steps, observe="frame")

    assert "2 tap ok" in out.text and "screen:" not in out.text
    assert out.jpeg == encode_view_jpeg(pixels)
    assert out.observed_after >= pc.rig.revision.finished_at
    assert out.listing is None and out.detect == ()
    camera.preview_with_time.assert_called_once()
    camera.snapshot.assert_not_called()
    detect.assert_not_called()
    assess.assert_not_called()
    sleep.assert_not_called()


def test_frame_timeout_preserves_action_result_without_repeating_motion(pc, wire_rig):
    arm, camera = wire_rig(pc.rig)
    camera.preview_with_time.return_value = None

    out = pc.tap([0.1, 0.1, 0.2, 0.2], observe="frame")

    assert out.text.startswith("Tapped") and out.jpeg is None
    arm.tap.assert_called_once()
    camera.preview_with_time.assert_called_once()
    camera.snapshot.assert_not_called()


def test_intervening_gesture_cannot_supply_previous_gestures_frame(
    mocker, pc, wire_rig
):
    arm, _ = wire_rig(pc.rig)

    def interrupted(**kwargs):
        pc.go_back(observe="none")
        return perception.Preview(b"other screen", time.time())

    mocker.patch.object(pc.perception, "preview", side_effect=interrupted)

    out = pc.tap([0.1, 0.1, 0.2, 0.2], observe="frame")

    assert out.text.startswith("Tapped") and out.jpeg is None
    arm.tap.assert_called_once()
    arm.swipe_to.assert_called_once()


def test_invalid_observation_rejected_before_motion(pc, wire_rig):
    arm, camera = wire_rig(pc.rig)
    with pytest.raises(ValueError, match="observe"):
        pc.home_screen(observe="video")
    assert not arm.method_calls and not camera.method_calls


@pytest.mark.parametrize(
    "step",
    [
        {"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2], "observe": "none"},
        {
            "tool_name": "swipe",
            "arg": {"bbox": [0.1, 0.1, 0.2, 0.2], "direction": "up", "observe": "peek"},
        },
    ],
)
def test_nested_observation_rejected_before_first_step(pc, wire_rig, step):
    arm, camera = wire_rig(pc.rig)
    with pytest.raises(ValueError, match="observe once"):
        pc.sequence([{"tool_name": "tap", "arg": [0.1, 0.1, 0.2, 0.2]}, step])
    assert not arm.method_calls and not camera.method_calls


def test_gesture_returns_fused_view(mocker, pc: PhysiClaw, wire_rig) -> None:
    # The after-frame that feeds the verdict also feeds detection: the
    # gesture result carries the annotated JPEG + listing like a peek.
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [before, after])

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.jpeg == b"VIEW_JPG"
    assert out.listing == "LISTING"


def test_gesture_view_fails_open_when_detection_raises(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    _, camera = wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    camera.snapshot.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    mocker.patch.object(perception, "rectify_phone_screen", side_effect=[before, after])
    mocker.patch.object(
        pc.perception, "detect", side_effect=RuntimeError("model missing")
    )

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    # Verdict still attaches; only the view is absent.
    assert out.text.endswith("| screen: changed")
    assert out.jpeg is None and out.listing is None


def test_gesture_view_absent_without_after_frame(
    mocker, pc: PhysiClaw, wire_rig
) -> None:
    _, camera = wire_rig(pc.rig)
    camera.snapshot.return_value = None  # camera down

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.text == "Tapped at bbox [0.1, 0.1, 0.2, 0.2]"
    assert out.jpeg is None and out.listing is None


# ---------- macro gestures ----------


def test_home_screen_swipes_up_on_the_tilted_phone(pc: PhysiClaw, tilted_arm) -> None:
    out = pc.home_screen()

    assert "Went to home screen" in out.text
    # Home swipes from (0.5, 0.97) to (0.5, 0.22) along the phone.
    tilted_arm.rapid_to.assert_any_call(pytest.approx(37.24), pytest.approx(167.5))
    tilted_arm.swipe_to.assert_called_once()
    assert tilted_arm.swipe_to.call_args.args[:2] == pytest.approx((43.24, 55.0))


def test_setup_home_skips_detectors_with_a_valid_frame(mocker, pc, tilted_arm) -> None:
    frame = np.full((200, 100, 3), 128, dtype=np.uint8)
    encode = _wire_verdict_frames(mocker, pc, [frame, frame])

    pc.return_home_for_setup()

    tilted_arm.swipe_to.assert_called_once()
    encode.assert_called_once_with(frame)
    pc.perception.detect.assert_not_called()


def test_go_back_swipes_right(pc: PhysiClaw, wire_rig) -> None:
    wire_rig(pc.rig)

    out = pc.go_back()

    assert "Swiped right from the left edge" in out.text


def test_go_back_dwells_at_the_edge(pc: PhysiClaw, wire_rig) -> None:
    # The interactive-pop recognizer only arms when the touch-down is
    # seen inside the edge zone — the recipe's start_dwell must reach
    # arm.swipe_to.
    arm, _ = wire_rig(pc.rig)

    pc.go_back()

    kwargs = arm.swipe_to.call_args.kwargs
    assert kwargs["start_dwell"] == gestures.BACK_EDGE_DWELL_SECONDS


def test_force_quit_runs_the_four_step_recipe(pc: PhysiClaw, wire_rig) -> None:
    arm, _ = wire_rig(pc.rig)

    out = pc.force_quit()

    assert "Force-quit" in out.text
    # open + card drag + fling, then the dismiss tap.
    assert arm.swipe_to.call_count == 3
    assert arm.tap.call_count == 1


def test_force_quit_open_swipe_holds_before_lift(pc: PhysiClaw, wire_rig) -> None:
    # The pause before the lift is what iOS reads as "switcher" — the
    # recipe's end_dwell must reach arm.swipe_to on the OPEN swipe only.
    arm, _ = wire_rig(pc.rig)

    pc.force_quit()

    dwells = [c.kwargs["end_dwell"] for c in arm.swipe_to.call_args_list]
    assert dwells[0] == gestures.SWITCHER_HOLD_SECONDS
    assert dwells[1:] == [0.0, 0.0]


# ---------- camera-quality warning (AF/AE failure) ----------


def test_peek_keeps_quality_warning_outside_listing(
    mocker, pc: PhysiClaw, wire_rig, quality_monitor
) -> None:
    _wire_peek(mocker, pc, wire_rig, listing="rows")
    quality_monitor.observe.return_value = "⚠ camera: bad"

    view = pc.peek()

    assert view.listing == "rows"
    assert view.warning == "⚠ camera: bad"


def test_gesture_view_carries_quality_warning(
    mocker, pc: PhysiClaw, wire_rig, quality_monitor
) -> None:
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [before, after])
    quality_monitor.observe.return_value = "⚠ camera: bad"

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.listing == "LISTING"
    assert out.text.endswith("| screen: changed\n⚠ camera: bad")
    assert out.warning == "⚠ camera: bad"


def test_gesture_warning_rides_action_text_when_detect_fails(
    mocker, pc: PhysiClaw, wire_rig, quality_monitor
) -> None:
    # Detection crashing must not silence the observation: a blurry/blown
    # frame is a plausible CAUSE of the failed view, so with no listing to
    # carry the ⚠ line it rides the action text instead.
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [before, after])
    mocker.patch.object(pc.perception, "detect", side_effect=RuntimeError("model gone"))
    quality_monitor.observe.return_value = "⚠ camera: bad"

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.listing is None
    assert out.text.endswith("\n⚠ camera: bad")
    quality_monitor.observe.assert_called_once()


def test_quality_check_failure_never_costs_the_view(
    mocker, pc: PhysiClaw, wire_rig, quality_monitor
) -> None:
    wire_rig(pc.rig)
    before = np.full((200, 100, 3), 128, dtype=np.uint8)
    after = np.full((200, 100, 3), 30, dtype=np.uint8)
    _wire_verdict_frames(mocker, pc, [before, after])
    quality_monitor.observe.side_effect = RuntimeError("boom")

    out = pc.tap([0.1, 0.1, 0.2, 0.2])

    assert out.listing == "LISTING"  # fail-open: view intact, no line
