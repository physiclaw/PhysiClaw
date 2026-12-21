"""Tests for `physiclaw.core.orchestration.observation` — GestureObserver.

The observer takes plain `park` / `grab` / `detect` callables, so the
grab-retry, verdict, and warning-attachment logic is tested here without
an arm, camera, or the orchestrator's wiring (that wiring is covered in
test_orchestrator.py)."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from physiclaw.core.hardware.frame_reader import PublishedFrame
from physiclaw.core.orchestration import observation
from physiclaw.core.orchestration.observation import GestureObserver, GestureResult
from physiclaw.core.vision import quality


def _sharp() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, size=(200, 100, 3), dtype=np.uint8)


def _flat(value: int = 128) -> np.ndarray:
    return np.full((200, 100, 3), value, dtype=np.uint8)


def _blurred() -> np.ndarray:
    frame = _flat(145)
    frame[80:120, 30:70] = 60
    return cv2.GaussianBlur(frame, (0, 0), 1.6)


def _blown() -> np.ndarray:
    """Washed-out frame: a large clipped block on a dark screen — the
    two-factor blown rule fires (clip 30%, median 50)."""
    frame = np.full((200, 100, 3), 50, dtype=np.uint8)
    frame[:60, :] = 255
    return frame


def _observer(frames: list[np.ndarray], *, detect=None, fix=None) -> GestureObserver:
    """Use a scripted sequence with warnings and gesture delays disabled.

    Flat test frames cannot confirm focus. Only retry tests enable the
    gesture focus check so other tests consume one frame per grab.
    """
    it = iter(PublishedFrame(frame, 100.0 + i) for i, frame in enumerate(frames))
    monitor = MagicMock()
    monitor.observe.return_value = None
    obs = GestureObserver(
        park=MagicMock(),
        grab=lambda: next(it),
        detect=detect or MagicMock(return_value=("LISTING", _flat())),
        monitor=monitor,
        fix_exposure=fix,
    )
    obs.GESTURE_SETTLE_SECONDS = 0
    obs.GRAB_BLUR_THRESHOLD = 0
    return obs


def test_grab_screen_parks_before_grabbing() -> None:
    order = []

    def grab():
        order.append("grab")
        return PublishedFrame(_sharp(), 100.0)

    obs = GestureObserver(
        park=lambda: order.append("park"),
        grab=grab,
        detect=MagicMock(),
    )
    obs.GRAB_BLUR_THRESHOLD = 50.0

    obs.grab_screen()

    assert order == ["park", "grab"]


def test_grab_screen_returns_sharp_frame_without_retry(mocker) -> None:
    sleep = mocker.patch.object(time, "sleep")
    obs = _observer([_sharp()])
    obs.GRAB_BLUR_THRESHOLD = 50.0

    g = obs.grab_screen()

    assert g.sharp is True
    sleep.assert_not_called()


def test_sparse_sharp_peek_and_gesture_are_comparable_without_retry(mocker):
    sleep = mocker.patch.object(time, "sleep")
    frame = np.full((960, 480, 3), 145, dtype=np.uint8)
    frame[460:500, 220:260] = 60
    obs = _observer([frame, frame])
    obs.GRAB_BLUR_THRESHOLD = quality.BLUR_THRESHOLD

    peek = obs.peek_frame()
    gesture = obs.grab_screen()

    assert peek.report is not None and peek.report.sharpness < quality.BLUR_THRESHOLD
    assert peek.comparable_to(gesture)
    sleep.assert_not_called()


def test_grab_screen_settles_before_capture(mocker) -> None:
    sleep = mocker.patch.object(time, "sleep")
    obs = _observer([_sharp()])
    obs.GRAB_BLUR_THRESHOLD = 50.0

    obs.grab_screen(settle=1.5)

    sleep.assert_called_once_with(1.5)


@pytest.mark.parametrize("first", [_blurred, _flat])
def test_grab_screen_retries_once_when_focus_is_unconfirmed(mocker, first) -> None:
    sleep = mocker.patch.object(time, "sleep")
    sharp = _sharp()
    obs = _observer([first(), sharp])
    obs.GRAB_BLUR_THRESHOLD = 50.0

    g = obs.grab_screen()

    assert g.frame is sharp
    assert g.sharp is True
    assert g.observed_after == 101.0
    sleep.assert_called_once_with(obs.GRAB_RETRY_SECONDS)


def test_grab_screen_retries_once_when_blown(mocker) -> None:
    # A washed-out frame (exposure not yet settled after the screen
    # flipped dark→bright) gets the same wait-and-regrab as blur.
    sleep = mocker.patch.object(time, "sleep")
    sharp = _sharp()
    obs = _observer([_blown(), sharp])  # blur disabled by _observer

    g = obs.grab_screen()

    assert g.frame is sharp
    assert g.sharp is True
    sleep.assert_called_once_with(obs.GRAB_RETRY_SECONDS)


def test_grab_screen_flags_frame_still_blurry_after_retry(mocker) -> None:
    # The retry frame is kept for the fused view but flagged unsharp so
    # the caller withholds the verdict (blur diffs as changed everywhere).
    mocker.patch.object(time, "sleep")
    blurry = _blurred()
    obs = _observer([blurry, blurry])
    obs.GRAB_BLUR_THRESHOLD = 50.0

    g = obs.grab_screen()

    assert g.frame is blurry
    assert g.sharp is False
    assert g.report is not None and g.report.blurry


def test_grab_screen_fixes_exposure_when_retry_stays_blown(mocker) -> None:
    # Still blown after the settle-retry = the exposure itself is wrong,
    # not settling: the injected tune runs and the corrected frame ships
    # instead of a washed-out one. The retuned flag tells with_view to
    # withhold the verdict (exposure changed mid-pair).
    mocker.patch.object(time, "sleep")
    fix = MagicMock()
    good = _sharp()
    obs = _observer([_blown(), _blown(), good], fix=fix)

    g = obs.grab_screen()

    fix.assert_called_once()
    assert g.frame is good
    assert g.retuned is True
    assert g.observed_after == 102.0
    assert g.report is not None
    assert not g.report.blown


def test_grab_screen_keeps_blown_frame_without_a_fixer(mocker) -> None:
    # No fix_exposure injected → old behavior: the blown retry frame
    # ships (with the ⚠ warning attached downstream).
    mocker.patch.object(time, "sleep")
    blown = _blown()
    obs = _observer([_blown(), blown])

    g = obs.grab_screen()

    assert g.frame is blown
    assert g.retuned is False
    assert g.report is not None
    assert g.report.blown


def test_grab_screen_fix_crash_keeps_blown_frame(mocker) -> None:
    # Fail-open: a crashing tune never costs the view — but it still
    # counts as retuned: a tune that died mid-run may have moved the
    # exposure, and a pair diffed across exposures reads as changed
    # everywhere (a false `changed` would reset the stuck guard).
    mocker.patch.object(time, "sleep")
    blown = _blown()
    obs = _observer([_blown(), blown], fix=MagicMock(side_effect=RuntimeError("boom")))

    g = obs.grab_screen()

    assert g.frame is blown
    assert g.retuned is True
    assert g.observed_after == 101.0
    assert g.report is not None
    assert g.report.blown


def test_grab_screen_regrab_crash_after_tune_still_flags_retuned(mocker) -> None:
    # The tune succeeded but the corrected regrab failed: the exposure
    # HAS changed while the kept frame predates it — the caller must
    # withhold the verdict, so retuned stays True (the old flag conflated
    # "tune ran" with "regrab succeeded" and reported False here).
    mocker.patch.object(time, "sleep")
    blown = _blown()
    frames = iter([PublishedFrame(_blown(), 100.0), PublishedFrame(blown, 101.0)])

    def grab():
        try:
            return next(frames)
        except StopIteration:
            raise RuntimeError("camera hiccup") from None

    obs = GestureObserver(
        park=MagicMock(),
        grab=grab,
        detect=MagicMock(),
        monitor=MagicMock(observe=MagicMock(return_value=None)),
        fix_exposure=MagicMock(),
    )
    obs.GESTURE_SETTLE_SECONDS = 0
    obs.GRAB_BLUR_THRESHOLD = 0

    g = obs.grab_screen()

    assert g.frame is blown  # the pre-tune frame still serves the view
    assert g.observed_after == 101.0  # Failed recovery cannot refresh its age.
    assert g.retuned is True
    assert g.report is not None
    assert g.report.blown  # the report describes the returned frame


def test_grab_screen_fixes_deferred_tune_on_clean_bright_frame(mocker) -> None:
    # The injected predicate can demand a fix on a CLEAN frame too — the
    # deferred-tune case: the first bright reference after a cold start
    # gets tuned inline, without a settle-retry (nothing is settling).
    sleep = mocker.patch.object(time, "sleep")
    fix = MagicMock()
    first, corrected = _sharp(), _sharp()
    calls = []

    def needs_fix(report):
        calls.append(report)
        return len(calls) == 1  # fix the first grab, accept the regrab

    obs = _observer([first, corrected], fix=fix)
    obs._needs_fix = needs_fix

    g = obs.grab_screen()

    fix.assert_called_once()
    assert g.frame is corrected
    assert g.retuned is True
    sleep.assert_not_called()  # no blur/blown retry preceded the fix


def test_grab_screen_fails_open_when_grab_raises() -> None:
    # The view is best-effort — a camera failure must never fail a gesture.
    def grab():
        raise RuntimeError("camera down")

    obs = GestureObserver(park=MagicMock(), grab=grab, detect=MagicMock())

    assert obs.grab_screen() == observation.Grab(
        frame=None, report=None, sharp=False, retuned=False
    )


def test_grab_screen_fails_open_when_park_raises() -> None:
    obs = GestureObserver(
        park=MagicMock(side_effect=RuntimeError("arm jammed")),
        grab=MagicMock(),
        detect=MagicMock(),
    )

    assert obs.grab_screen() == observation.Grab(
        frame=None, report=None, sharp=False, retuned=False
    )


def test_peek_frame_returns_sharp_frame_without_retry(mocker) -> None:
    sleep = mocker.patch.object(time, "sleep")
    frame = _sharp()
    obs = _observer([frame])

    grab = obs.peek_frame()
    assert grab.frame is frame
    sleep.assert_not_called()


def test_peek_frame_retries_once_and_keeps_retry_frame(mocker) -> None:
    # A low-detail retry still supplies an image, without a second retry.
    sleep = mocker.patch.object(time, "sleep")
    retry = _flat()
    obs = _observer([_flat(), retry])

    grab = obs.peek_frame()
    assert grab.frame is retry
    assert grab.report is not None and grab.report.edge_focus == "unknown"
    assert not grab.sharp and not grab.report.blurry
    sleep.assert_called_once_with(obs.PEEK_RETRY_SECONDS)


def test_peek_frame_retries_once_when_blown(mocker) -> None:
    # Blown covers the post-flip exposure transient; blur is disabled here so the
    # washout is what triggers the retry.
    sleep = mocker.patch.object(time, "sleep")
    retry = _flat()
    obs = _observer([_blown(), retry])
    obs.PEEK_BLUR_THRESHOLD = 0

    grab = obs.peek_frame()
    assert grab.frame is retry
    sleep.assert_called_once_with(obs.PEEK_RETRY_SECONDS)


def test_peek_frame_fixes_exposure_when_retry_stays_blown(mocker) -> None:
    mocker.patch.object(time, "sleep")
    fix = MagicMock()
    good = _flat()
    obs = _observer([_blown(), _blown(), good], fix=fix)
    obs.PEEK_BLUR_THRESHOLD = 0

    grab = obs.peek_frame()

    fix.assert_called_once()
    assert grab.frame is good
    assert grab.report is not None
    assert not grab.report.blown
    assert grab.retuned  # the caller must not double-fire the background tune


def test_peek_frame_propagates_grab_failure() -> None:
    # Unlike grab_screen, a peek with no frame is a tool error — the
    # failure must reach the caller, not fail open.
    def grab():
        raise RuntimeError("camera down")

    obs = GestureObserver(park=MagicMock(), grab=grab, detect=MagicMock())

    with pytest.raises(RuntimeError, match="camera down"):
        obs.peek_frame()


# ---------- with_view: verdict ----------


def test_with_view_appends_changed_verdict(mocker) -> None:
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    obs = _observer([_flat(128), _flat(30)])

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted | screen: changed"


def test_with_view_appends_unchanged_verdict(mocker) -> None:
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    frame = _flat(128)
    obs = _observer([frame, frame.copy()])

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted | screen: no visible change"


def test_with_view_withholds_verdict_when_after_grab_retuned(mocker) -> None:
    # An inline exposure fix during the AFTER grab means the pair was
    # captured under different exposures — the diff would read "changed
    # everywhere", so the verdict is withheld (no marker), but the
    # corrected view still ships.
    mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    frames = [_flat(128), _blown(), _blown(), _flat(30)]
    obs = _observer(frames, fix=MagicMock())

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted"  # no verdict marker
    assert out.jpeg == b"VIEW_JPG"
    assert out.observed_after == 103.0


def test_with_view_withholds_verdict_when_before_grab_tune_regrab_fails(
    mocker,
) -> None:
    # An inline fix during the BEFORE grab whose regrab fails leaves the
    # kept before-frame on the OLD exposure while the after-grab captures
    # the new one — the pair is not comparable, so the verdict must be
    # withheld. (A before-grab fix whose regrab succeeds would be safe —
    # both frames share the new exposure — but the flag can't prove
    # which case happened, so both withhold: the fail-open direction.)
    mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    script = iter(
        [_blown(), _blown(), RuntimeError("camera hiccup"), _flat(30), _flat(30)]
    )

    def grab():
        step = next(script)
        if isinstance(step, Exception):
            raise step
        assert isinstance(step, np.ndarray)
        return PublishedFrame(step, 100.0)

    monitor = MagicMock()
    monitor.observe.return_value = None
    obs = GestureObserver(
        park=MagicMock(),
        grab=grab,
        detect=MagicMock(return_value=("LISTING", _flat())),
        monitor=monitor,
        fix_exposure=MagicMock(),
    )
    obs.GESTURE_SETTLE_SECONDS = 0
    obs.GRAB_BLUR_THRESHOLD = 0

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted"  # no verdict marker
    assert out.jpeg == b"VIEW_JPG"


def test_with_view_regrabs_after_brightness_flip(mocker) -> None:
    # A dark→bright flip between the pair (unlock: lock screen → home)
    # means the after frame was likely grabbed mid-transition — one extra
    # settle + regrab replaces it; the verdict still stands (both the
    # mid-transition and settled frames diff as changed).
    sleep = mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    settled = _flat(210)
    obs = _observer([_flat(30), _flat(220), settled])

    out = obs.with_view(lambda: "Acted")

    sleep.assert_called_once_with(obs.FLIP_SETTLE_SECONDS)
    assert out.text == "Acted | screen: changed"
    assert out.observed_after == 102.0


def test_failed_flip_regrab_keeps_after_view_and_time_but_withholds_verdict(mocker):
    mocker.patch.object(time, "sleep")
    obs = _observer([_flat(30), _flat(220)])

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted"
    assert out.jpeg is not None
    assert out.observed_after == 101.0


def test_failed_focus_retry_keeps_first_capture_and_time(mocker):
    mocker.patch.object(time, "sleep")
    first = _flat(90)
    obs = _observer([first])
    obs.GRAB_BLUR_THRESHOLD = 1

    grab = obs.grab_screen()

    assert grab.frame is first
    assert not grab.sharp
    assert grab.observed_after == 100.0


def test_with_view_no_flip_means_no_extra_grab(mocker) -> None:
    # Same-page delta stays under FLIP_MEDIAN_DELTA — exactly two grabs.
    sleep = mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    obs = _observer([_flat(128), _flat(150)])  # would StopIteration on a 3rd grab

    obs.with_view(lambda: "Acted")

    sleep.assert_not_called()


def test_with_view_unmarked_when_grabs_fail() -> None:
    # Fail open: no frames → no marker, gesture result intact.
    def grab():
        raise RuntimeError("camera down")

    obs = GestureObserver(park=MagicMock(), grab=grab, detect=MagicMock())

    out = obs.with_view(lambda: "Acted")

    assert out == GestureResult(text="Acted", jpeg=None, listing=None)


def test_with_view_withholds_verdict_when_focus_is_unconfirmed(mocker) -> None:
    mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    # Both low-detail captures need a retry.
    obs = _observer([_flat(128), _flat(128), _flat(30), _flat(30)])
    obs.GRAB_BLUR_THRESHOLD = float("inf")

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted"  # unmarked
    assert out.jpeg == b"VIEW_JPG"
    assert out.listing == "LISTING"


def test_with_view_verdict_diff_failure_fails_open(mocker) -> None:
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    mocker.patch.object(
        observation,
        "frames_changed",
        side_effect=RuntimeError("diff crashed"),
    )
    obs = _observer([_flat(128), _flat(30)])

    out = obs.with_view(lambda: "Acted")

    assert out.text == "Acted"  # unmarked, view intact
    assert out.listing == "LISTING"


# ---------- with_view: fused view ----------


def test_with_view_returns_fused_view(mocker) -> None:
    # The after-frame that feeds the verdict also feeds detection.
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    after = _flat(30)
    detect = MagicMock(return_value=("LISTING", _flat()))
    obs = _observer([_flat(128), after], detect=detect)

    out = obs.with_view(lambda: "Acted")

    assert out.jpeg == b"VIEW_JPG"
    assert out.listing == "LISTING"
    detect.assert_called_once_with(after, ("text", "icon"))


def test_with_view_fails_open_when_detection_raises(mocker) -> None:
    detect = MagicMock(side_effect=RuntimeError("model missing"))
    obs = _observer([_flat(128), _flat(30)], detect=detect)

    out = obs.with_view(lambda: "Acted")

    # Verdict still attaches; only the view is absent.
    assert out.text == "Acted | screen: changed"
    assert out.jpeg is None and out.listing is None


# ---------- with_view: quality warning ----------


def test_with_view_warning_preserves_listing(mocker) -> None:
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    obs = _observer([_flat(128), _flat(30)])
    assert isinstance(obs._quality.observe, Mock)
    obs._quality.observe.return_value = "⚠ camera: bad"

    out = obs.with_view(lambda: "Acted")

    assert out.listing == "LISTING"
    assert out.text == "Acted | screen: changed\n⚠ camera: bad"
    assert out.warning == "⚠ camera: bad"


def test_with_view_warning_rides_action_text_when_detect_fails(mocker) -> None:
    # Detection crashing must not silence the observation: a blurry/blown
    # frame is a plausible CAUSE of the failed view.
    detect = MagicMock(side_effect=RuntimeError("model gone"))
    obs = _observer([_flat(128), _flat(30)], detect=detect)
    assert isinstance(obs._quality.observe, Mock)
    obs._quality.observe.return_value = "⚠ camera: bad"

    out = obs.with_view(lambda: "Acted")

    assert out.listing is None
    assert out.text.endswith("\n⚠ camera: bad")


def test_with_view_keeps_frame_without_quality_report(mocker) -> None:
    obs = _observer([_flat()])
    after = observation.Grab(frame=_flat(), report=None, sharp=False, retuned=False)
    mocker.patch.object(obs, "_after_action", return_value=(after, False))
    mocker.patch.object(obs, "render_view", return_value=(b"VIEW_JPG", "LISTING"))
    observe = mocker.spy(obs, "observe_quality")

    out = obs.with_view(lambda: "Acted")

    assert out.jpeg == b"VIEW_JPG"
    assert out.warning is None
    observe.assert_not_called()


def test_with_view_no_quality_check_without_after_frame() -> None:
    def grab():
        raise RuntimeError("camera down")

    obs = GestureObserver(park=MagicMock(), grab=grab, detect=MagicMock())
    obs._quality = MagicMock()

    obs.with_view(lambda: "Acted")

    obs._quality.observe.assert_not_called()


# ---------- observe_quality ----------


def test_observe_quality_returns_warning_line() -> None:
    obs = _observer([])
    assert isinstance(obs._quality.observe, Mock)
    obs._quality.observe.return_value = "⚠ camera: bad"

    assert obs.observe_quality("peek", quality.assess(_flat())) == "⚠ camera: bad"


def test_quality_notices_follow_issue_changes_without_repeating_measurements(caplog):
    import logging

    obs = GestureObserver(park=MagicMock(), grab=MagicMock(), detect=MagicMock())
    reports = [
        quality.assess(frame)
        for frame in (
            _flat(0),
            _flat(1),
            _flat(128),
            _sharp(),
            _flat(0),
            _blurred(),
            _blown(),
        )
    ]
    with caplog.at_level(logging.DEBUG, logger=observation.__name__):
        warnings = [obs.observe_quality("peek", report) for report in reports]
    assert [i for i, warning in enumerate(warnings) if warning is None] == [3]
    notices = [r for r in caplog.records if r.levelno == logging.WARNING]
    dark = "Camera view — Too dark. Check whether the display is awake and text is visible."
    assert [r.console_message for r in notices] == [
        dark,
        quality.LOW_DETAIL_NOTE,
        dark,
        "Camera view — Blurry. Check whether text stays soft with the phone still.",
        "Camera view — Overexposed. Reduce exposure or glare.",
    ]
    assert sum("Camera view clear again" in r.getMessage() for r in caplog.records) == 1


def test_observe_quality_none_on_good_view() -> None:
    obs = _observer([])

    assert obs.observe_quality("peek", quality.assess(_sharp())) is None


def test_observe_quality_fails_open_on_crash() -> None:
    # A crash in the check never costs the view.
    obs = _observer([])
    assert isinstance(obs._quality.observe, Mock)
    obs._quality.observe.side_effect = RuntimeError("boom")

    assert obs.observe_quality("peek", quality.assess(_flat())) is None


def test_observe_quality_feeds_report_and_streak_to_on_quality() -> None:
    calls = []
    monitor = MagicMock()
    monitor.observe.return_value = None
    monitor.streak = 2
    obs = GestureObserver(
        park=MagicMock(),
        grab=MagicMock(),
        detect=MagicMock(),
        monitor=monitor,
        on_quality=lambda report, streak: calls.append((report, streak)),
    )

    obs.observe_quality("peek", quality.assess(_flat()))

    assert len(calls) == 1
    report, streak = calls[0]
    assert streak == 2 and report.median_luma == 128.0


def test_observe_quality_callback_crash_never_costs_the_view() -> None:
    monitor = MagicMock()
    monitor.observe.return_value = "⚠ camera: bad"
    monitor.streak = 1
    obs = GestureObserver(
        park=MagicMock(),
        grab=MagicMock(),
        detect=MagicMock(),
        monitor=monitor,
        on_quality=MagicMock(side_effect=RuntimeError("boom")),
    )

    assert obs.observe_quality("peek", quality.assess(_flat())) == "⚠ camera: bad"


def test_observe_quality_uses_real_monitor() -> None:
    # A flat frame gets a low-detail notice without diagnosing a focus fault.
    obs = GestureObserver(park=MagicMock(), grab=MagicMock(), detect=MagicMock())

    line = obs.observe_quality("peek", quality.assess(_flat()))

    assert line is not None and "⚠ camera" in line


# ---------- GestureResult ----------


def test_gesture_result_defaults_to_text_only() -> None:
    res = GestureResult(text="Acted")

    assert res.jpeg is None and res.listing is None
    with pytest.raises(AttributeError):
        res.text = "frozen"  # type: ignore[misc]


def test_grab_missing_frame_cannot_supply_screen_change_evidence():
    from dataclasses import replace

    frame = _flat(128)
    good = observation.Grab(frame, quality.assess(frame), sharp=True, retuned=False)
    missing = replace(good, frame=None)

    comparable = good.comparable_to(missing)

    assert comparable is False


def test_with_view_flip_regrab_skipped_when_after_was_retuned(mocker) -> None:
    # A dark after-frame the inline fix brightens jumps the median by
    # exposure, not a mid-transition flip — the flip settle+regrab would spend
    # seconds (and could re-fire the tune) to protect a verdict that is
    # already withheld.
    sleep = mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    # before (lit), dark after, tuned regrab — a flip regrab would be a
    # 4th grab and raise StopIteration.
    frames = iter([_flat(60), _flat(5), _flat(200)])
    monitor = MagicMock()
    monitor.observe.return_value = None
    obs = GestureObserver(
        park=MagicMock(),
        grab=lambda: PublishedFrame(next(frames), 100.0),
        detect=MagicMock(return_value=("LISTING", _flat())),
        monitor=monitor,
        fix_exposure=MagicMock(),
        needs_fix=lambda r: r.dark,
    )
    obs.GESTURE_SETTLE_SECONDS = 0
    obs.GRAB_BLUR_THRESHOLD = 0

    obs.with_view(lambda: "Acted")

    sleep.assert_not_called()  # no flip settle despite median 60 → 200


def test_with_view_flip_regrab_still_runs_when_only_before_was_retuned(mocker) -> None:
    # A before-grab retune says nothing about the AFTER frame — it can
    # still be exactly the mid-transition white-out the flip regrab
    # exists to catch, and the fused view (not just the withheld
    # verdict) would ship it.
    sleep = mocker.patch.object(time, "sleep")
    mocker.patch.object(observation, "encode_view_jpeg", return_value=b"VIEW_JPG")
    # before: dark → inline fix regrabs (40); after: 150 → delta 110
    # trips the flip → settle + 4th grab.
    frames = iter([_flat(5), _flat(40), _flat(150), _flat(150)])
    monitor = MagicMock()
    monitor.observe.return_value = None
    obs = GestureObserver(
        park=MagicMock(),
        grab=lambda: PublishedFrame(next(frames), 100.0),
        detect=MagicMock(return_value=("LISTING", _flat())),
        monitor=monitor,
        fix_exposure=MagicMock(),
        needs_fix=lambda r: r.dark,
    )
    obs.GESTURE_SETTLE_SECONDS = 0
    obs.GRAB_BLUR_THRESHOLD = 0

    obs.with_view(lambda: "Acted")

    sleep.assert_called_once_with(obs.FLIP_SETTLE_SECONDS)


def test_observe_quality_skips_on_quality_when_grab_was_retuned() -> None:
    # The inline tune already ran on this grab — feeding the report to
    # the background policy would schedule the identical probe again.
    calls: list[quality.QualityReport] = []
    monitor = MagicMock()
    monitor.observe.return_value = None
    obs = GestureObserver(
        park=MagicMock(),
        grab=MagicMock(),
        detect=MagicMock(),
        monitor=monitor,
        on_quality=lambda report, streak: calls.append(report),
    )

    obs.observe_quality("peek", quality.assess(_flat()), retuned=True)

    assert calls == []


def _sharp_exposure_frames():
    good = np.random.default_rng(47).integers(60, 140, (200, 100, 3), dtype=np.uint8)
    blown = good.copy()
    blown[:60] = 255
    dark = np.random.default_rng(48).integers(0, 30, (200, 100, 3), dtype=np.uint8)
    return {"good": good, "blown": blown, "dark": dark}


@pytest.mark.parametrize("bad_side", ["before", "after"])
@pytest.mark.parametrize("exposure", ["blown", "dark"])
def test_regression_bad_exposure_withholds_verdict_even_when_sharp(
    mocker, bad_side, exposure
):
    frames = _sharp_exposure_frames()
    pair = {"before": frames["good"], "after": frames["good"]}
    pair[bad_side] = frames[exposure]
    current = {"frame": pair["before"]}
    observer = GestureObserver(
        park=lambda: None,
        grab=lambda: PublishedFrame(current["frame"], 100.0),
        detect=lambda frame, kinds: ("elements", frame),
    )
    mocker.patch.object(time, "sleep")

    def act():
        current["frame"] = pair["after"]
        return "Tapped"

    result = observer.with_view(act)

    assert "screen:" not in result.text
    assert result.jpeg is not None
    assert quality.assess(frames[exposure]).sharpness >= observer.GRAB_BLUR_THRESHOLD


@given(
    median=st.floats(min_value=0, max_value=255),
    clip=st.floats(min_value=0, max_value=1),
    sharp=st.booleans(),
    retuned=st.booleans(),
)
def test_grab_comparison_is_symmetric_and_retuning_invalidates_it(
    median, clip, sharp, retuned
):
    from dataclasses import replace

    report = quality.QualityReport(200, clip, median, p99_luma=190)
    good = quality.QualityReport(200, 0, 100, p99_luma=190)
    candidate = observation.Grab(_sharp(), report, sharp, retuned)
    reference = observation.Grab(_sharp(), good, True, False)

    comparable = candidate.comparable_to(reference)

    assert comparable == reference.comparable_to(candidate)
    assert not candidate.comparable_to(replace(reference, retuned=True))
