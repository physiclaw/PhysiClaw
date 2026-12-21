"""Tests for `physiclaw.core.hardware.exposure` — the convergence loop."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from hypothesis import given
from hypothesis import strategies as st

from physiclaw.core.hardware import exposure
from physiclaw.core.hardware.exposure import converge
from physiclaw.core.vision.quality import QualityReport


def _r(median: float, clip: float = 0.0, sharp: float = 500.0) -> QualityReport:
    return QualityReport(sharpness=sharp, clip_pct=clip, median_luma=median)


GOOD = _r(120.0)
BLOWN = _r(150.0, clip=0.3)  # clip > 12% on a non-white screen


class Rig:
    """Fake camera: metered luma is a function of the current exposure
    state, so the loop's steps show up as measured changes (or don't,
    for the driver-ignores case)."""

    def __init__(
        self,
        auto_report: QualityReport | None,
        luma_of_exp: Mapping[int, QualityReport | None],
    ) -> None:
        self._auto = auto_report
        self._luma = luma_of_exp
        self.mode = "auto"
        self.exposure: int | None = None
        self.auto_calls = 0
        self.manual_calls: list[int] = []

    def set_auto(self) -> None:
        self.mode = "auto"
        self.auto_calls += 1

    def set_manual(self, value: int) -> None:
        self.mode = "manual"
        self.exposure = value
        self.manual_calls.append(value)

    def meter(self) -> QualityReport | None:
        if self.mode == "auto":
            return self._auto
        assert self.exposure is not None
        return self._luma[self.exposure]


def test_in_band_as_is_touches_nothing() -> None:
    rig = Rig(GOOD, {})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "auto"
    assert rig.auto_calls == 0 and rig.manual_calls == []


def test_ae_reassert_recovers_without_manual() -> None:
    # Bad as-is; good after re-assert (the settled meter reads twice to
    # confirm the firmware AE loop has stopped moving).
    reports = iter([BLOWN, GOOD, GOOD])
    rig = Rig(GOOD, {})

    res = converge(
        lambda: next(reports),
        rig.set_auto,
        rig.set_manual,
        start=-6,
    )

    assert res.ok and res.mode == "auto"
    assert rig.auto_calls == 1 and rig.manual_calls == []
    assert "re-assert" in res.detail


def test_ae_reassert_meters_until_luma_settles() -> None:
    # The firmware AE re-converges over frames: consecutive reads that
    # still disagree are re-metered (bounded), and the settled value is
    # the one judged.
    reports = iter([BLOWN, _r(40.0), _r(110.0), _r(112.0)])
    rig = Rig(GOOD, {})

    res = converge(
        lambda: next(reports),
        rig.set_auto,
        rig.set_manual,
        start=-6,
    )

    assert res.ok and res.mode == "auto"
    assert "re-assert" in res.detail


def test_converges_manually_stepping_darker() -> None:
    # AE keeps blowing the frame; -6 is still blown, -7 lands in band.
    rig = Rig(BLOWN, {-6: _r(180.0, clip=0.2), -7: _r(120.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "manual" and res.exposure == -7
    assert rig.manual_calls == [-6, -7]


def test_driver_ignoring_sets_reverts_to_auto() -> None:
    # Manual sets produce the exact same luma step after step: the
    # classic ignored-write case (opencv#9738) — stall check must catch
    # it. Detection takes two manual reads: step 1 compares against the
    # auto baseline, which a working driver can legitimately match.
    rig = Rig(BLOWN, {-6: BLOWN, -7: BLOWN})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert not res.ok and res.mode == "auto"
    assert rig.manual_calls == [-6, -7]
    assert rig.auto_calls == 2  # phase-2 re-assert + final revert
    assert "ignores" in res.detail


def test_first_step_matching_auto_brightness_is_not_a_stall() -> None:
    # A manual start whose effective brightness matches what AE had
    # converged to is normal, not a driver ignoring writes: the search
    # must continue stepping — the next darker step lands in band. The
    # old first-step stall check aborted here and looped futile re-tunes.
    hot = _r(150.0, clip=0.05)  # over TUNE_CLIP_PCT, under the blown rule
    rig = Rig(hot, {-6: hot, -7: _r(120.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "manual" and res.exposure == -7
    assert rig.manual_calls == [-6, -7]


def test_in_band_step_is_accepted_however_little_the_luma_moved() -> None:
    # A step that lands in band is a success even when the median barely
    # moved from the previous read — the in-band accept must run before
    # the stall judgment, or a marginal AE state one step from the band
    # gets rejected as "driver ignores or clamps writes".
    rig = Rig(_r(130.0, clip=0.03), {-6: _r(129.0, clip=0.01)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "manual" and res.exposure == -6


def test_oscillation_holds_darkest_usable_step() -> None:
    # Band lies between -7 (crushed dark) and -6 (some clip, but under
    # the warning threshold and bright enough): after two direction
    # flips the loop stops and holds the darkest usable try.
    rig = Rig(BLOWN, {-6: _r(160.0, clip=0.08), -7: _r(18.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert not res.ok and res.mode == "manual" and res.exposure == -6
    assert rig.manual_calls[-1] == -6  # re-applied as the held value
    assert "between steps" in res.detail


def test_oscillation_with_no_usable_step_reverts_to_auto() -> None:
    # -6 is heavily clipped and -7 is crushed to black: neither may be
    # held (a black frame passes "not blown" but is useless — the old
    # rule froze exactly such frames). With nothing usable, auto it is.
    rig = Rig(BLOWN, {-6: _r(180.0, clip=0.2), -7: _r(15.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert not res.ok and res.mode == "auto"
    assert "no usable step" in res.detail


def test_meter_losing_frames_mid_stepping_fails_open() -> None:
    # as-is, settled post-re-assert pair, then step 1 loses the frame
    # (the trailing None feeds the baseline read after the revert)
    reports = iter([BLOWN, BLOWN, BLOWN, None, None])
    rig = Rig(BLOWN, {})

    res = converge(
        lambda: next(reports),
        rig.set_auto,
        rig.set_manual,
        start=-6,
    )

    assert not res.ok and res.mode == "auto"
    assert rig.auto_calls == 2  # re-assert + final revert
    # A meter-dead camera defers as a baseline-less sentinel — the
    # dark-hold must engage, or every dark view re-fires the tune.
    assert res.deferred and res.median is None


def test_start_is_clamped_into_range() -> None:
    rig = Rig(BLOWN, {exposure.MIN_EXPOSURE: _r(230.0, clip=0.2)})

    converge(rig.meter, rig.set_auto, rig.set_manual, start=-99)

    assert rig.manual_calls[0] == exposure.MIN_EXPOSURE


def test_range_exhaustion_reverts_to_auto() -> None:
    # Every step measures darker but stays blown; from MIN_EXPOSURE the
    # next darker step clamps to itself → range exhausted → auto.
    luma = {e: _r(150.0 + 5 * e, clip=0.3) for e in range(exposure.MIN_EXPOSURE, -5)}
    rig = Rig(BLOWN, luma)

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-6,
        max_steps=20,
    )

    assert not res.ok and res.mode == "auto"
    assert rig.manual_calls[-1] == exposure.MIN_EXPOSURE
    assert "exhausted" in res.detail


def test_prefer_auto_false_skips_reassert_and_keeps_best_manual() -> None:
    # User pinned manual in config: no AE re-assert, and on failure the
    # best (darkest usable) step is held instead of reverting.
    rig = Rig(
        BLOWN,
        {-6: _r(190.0, clip=0.2), -7: _r(185.0, clip=0.2), -8: _r(40.0, clip=0.05)},
    )

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-6,
        max_steps=3,
        prefer_auto=False,
    )

    assert not res.ok and res.mode == "manual" and res.exposure == -8
    assert rig.auto_calls == 0
    assert "auto disabled" in res.detail


def test_prefer_auto_false_holds_manual_start_when_no_step_is_usable() -> None:
    # Pinned manual + no usable step at all (best stays None): must still
    # NOT flip to firmware AE the user disabled — hold the start value.
    rig = Rig(BLOWN, {-6: _r(180.0, clip=0.2), -7: _r(15.0)})

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-6,
        prefer_auto=False,
    )

    assert not res.ok and res.mode == "manual" and res.exposure == -6
    assert rig.auto_calls == 0
    assert rig.manual_calls[-1] == -6


def test_prefer_auto_false_clamps_held_start_into_range() -> None:
    # Pinned manual + no usable step, with a config start ABOVE the
    # range: the held fallback must be the clamped start (the value the
    # stepping loop actually ran), never the raw out-of-range config one.
    rig = Rig(BLOWN, {-4: _r(180.0, clip=0.2), -5: _r(15.0)})

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-3,  # above MAX_EXPOSURE
        prefer_auto=False,
    )

    assert not res.ok and res.mode == "manual"
    assert res.exposure == exposure.MAX_EXPOSURE
    assert rig.manual_calls[-1] == exposure.MAX_EXPOSURE


def test_blob_blown_frame_steps_darker_to_a_clean_hold() -> None:
    # Low global clip but a burned icon grid: not acceptable as-is (the
    # QualityMonitor would flag it — a no-op re-tune loop otherwise),
    # and the step direction must be DARKER — the icons are clipped even
    # though the clip fraction alone reads "fine, go brighter".
    blob_blown = QualityReport(
        sharpness=500.0, clip_pct=0.015, median_luma=210.0, white_blobs=14
    )
    rig = Rig(
        blob_blown,
        {
            -6: QualityReport(
                sharpness=500.0, clip_pct=0.01, median_luma=180.0, white_blobs=14
            ),
            -7: _r(120.0),
        },
    )

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "manual" and res.exposure == -7
    assert rig.manual_calls == [-6, -7]


def test_washed_white_frame_steps_darker() -> None:
    # Whites washed to ~245: a high highlight fraction that does NOT clip at
    # 250 and has no icon blobs, so clip/blob alone read "fine, go brighter".
    # It's blown (washed + featureless), so the stepper must go DARKER —
    # the direction test must mirror blown's washed clause.
    washed = QualityReport(
        sharpness=60.0, clip_pct=0.0, median_luma=245.0, highlight_pct=0.9
    )
    rig = Rig(washed, {-6: washed, -7: _r(120.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "manual" and res.exposure == -7
    assert rig.manual_calls == [-6, -7]  # darker, not brighter


def test_night_dim_screen_tunes_brighter_into_band() -> None:
    # The night-unlock failure case: a lit-but-dim night screen under
    # a stale bright-scene value. The tune must brighten into band — a
    # pre-stepping dark deferral here leaves the passcode keypad
    # unreadable all night.
    rig = Rig(_r(12.0), {-6: _r(14.0), -5: _r(22.0), -4: _r(120.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "manual" and res.exposure == -4
    assert not res.deferred
    assert rig.manual_calls == [-6, -5, -4]  # monotonically brighter


def test_asleep_screen_brightening_probe_then_defers() -> None:
    # A dark screen gets the brightening probe first — but when even the
    # ceiling can't lift the crop above the reference floor, the screen
    # is asleep: revert to AE and defer until the scene changes. The
    # sub-reference luma creep (5→6→7, under LUMA_STALL_EPSILON) must
    # NOT read as "driver ignores or clamps writes": a black screen
    # can't move the meter regardless of the driver.
    rig = Rig(_r(5.0), {-6: _r(5.0), -5: _r(6.0), -4: _r(7.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.deferred and not res.ok and res.mode == "auto"
    assert rig.manual_calls == [-6, -5, -4]  # probed to the ceiling
    assert rig.auto_calls == 2  # the phase-2 re-assert + the final revert
    assert "crop still dark" in res.detail
    # The baseline is metered AFTER the revert to auto (same regime as
    # the views wants_retry will judge) — not the ceiling's 7.0.
    assert res.median == 5.0


def test_asleep_screen_defers_while_honoring_pinned_manual() -> None:
    # User pinned manual in config: the asleep deferral must not flip
    # the camera to auto behind their back.
    rig = Rig(_r(5.0), {-6: _r(5.0), -5: _r(6.0), -4: _r(7.0)})

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-6,
        prefer_auto=False,
    )

    assert res.deferred and not res.ok and res.mode == "manual"
    assert rig.auto_calls == 0
    # The last probed step is held (here the brightest — this dark walk
    # is monotone): re-crushing back to the start would undo the very
    # brightening the probe just proved least-bad.
    assert rig.manual_calls[-1] == -4
    assert res.median == 7.0  # baseline metered under the held -4


def test_max_steps_dark_ending_holds_a_probed_value() -> None:
    # The stepping loop advances `exp` past the last probe at the bottom
    # of each iteration, so a search that runs out of max_steps mid-band
    # exits with `exp` one un-probed step ahead. The pinned-manual dark
    # ending must hold the last value actually set AND metered — never
    # write an exposure the search learned nothing about.
    rig = Rig(_r(5.0), {-8: _r(5.0), -7: _r(6.0)})

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-8,
        max_steps=2,
        prefer_auto=False,
    )

    assert res.deferred and not res.ok
    assert res.exposure == -7  # last probed, not the advanced -6
    assert rig.manual_calls == [-8, -7, -7]


def test_max_steps_bounds_the_search() -> None:
    rig = Rig(
        BLOWN,
        {-6: _r(190.0, clip=0.2), -7: _r(185.0, clip=0.2), -8: _r(180.0, clip=0.2)},
    )

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-6,
        max_steps=3,
    )

    assert len(rig.manual_calls) == 3
    assert res.mode == "auto" and not res.ok


def test_dim_screen_stuck_at_ceiling_defers_with_recorded_median() -> None:
    # Brightening helps but can't clear the dark floor: without a
    # deferral this outcome would re-fire a full tune on every view of
    # the unchanged scene — wants_retry keys off the recorded median.
    rig = Rig(_r(12.0), {-6: _r(14.0), -5: _r(19.0), -4: _r(23.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.deferred and not res.ok
    # Baseline under the restored auto state (12), not the ceiling's 23
    # — the views wants_retry judges are captured under auto too.
    assert res.median == 12.0
    assert "crop still dark" in res.detail


def test_wants_retry_fires_on_dark_view_without_deferral() -> None:
    assert exposure.wants_retry(None, _r(10.0)) is True
    assert exposure.wants_retry(None, _r(120.0)) is False


def test_wants_retry_holds_while_the_scene_stays_dark() -> None:
    held = exposure.TuneResult("auto", None, False, "dark", deferred=True, median=7.0)

    assert exposure.wants_retry(held, _r(8.0)) is False  # unchanged scene
    assert exposure.wants_retry(held, _r(30.0)) is True  # visibly brighter


def test_wants_retry_medianless_sentinel_holds_through_dark_band() -> None:
    # Crash / meter-failure sentinel: no baseline to compare against, so
    # the hold spans the whole dark band (a mid-band release would let a
    # persistently-crashing tune re-fire on every 15-25-luma view) and
    # releases on the first clearly-lit view.
    held = exposure.TuneResult("auto", None, False, "crashed", deferred=True)

    assert exposure.wants_retry(held, _r(10.0)) is False
    assert exposure.wants_retry(held, _r(18.0)) is False
    assert exposure.wants_retry(held, _r(40.0)) is True


def test_max_exposure_param_caps_the_brightening_ladder() -> None:
    # Unpinned-lens rigs pass the -5 ceiling: the -4 stop costs ~16fps,
    # and live AF hunts outlive the view settle at that rate (measured).
    rig = Rig(_r(12.0), {-6: _r(14.0), -5: _r(19.0)})

    res = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=-6,
        max_exposure=exposure.UNPINNED_MAX_EXPOSURE,
    )

    assert res.deferred
    assert rig.manual_calls == [-6, -5]  # never steps to -4


@pytest.mark.parametrize("p99, lit_detail", [(250.0, False), (131.0, True)])
def test_converge_accepts_correctly_exposed_dark_content(p99, lit_detail) -> None:
    # Bright text may occupy less than 1% of a sparse dark-mode view.
    dark_ui = QualityReport(
        sharpness=400.0,
        clip_pct=0.01,
        median_luma=7.0,
        p99_luma=p99,
        lit_detail=lit_detail,
    )
    assert not exposure.wants_retry(None, dark_ui)
    rig = Rig(dark_ui, {})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.ok and res.mode == "auto"
    assert rig.manual_calls == []


def test_failed_tune_holds_against_the_restored_scene() -> None:
    # The livelock guard: the baseline is metered under the RESTORED
    # state, so the very views that follow the failure judge as
    # "unchanged" and do not re-fire the tune.
    rig = Rig(_r(12.0), {-6: _r(14.0), -5: _r(19.0), -4: _r(23.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert exposure.wants_retry(res, _r(12.0)) is False  # same scene
    assert exposure.wants_retry(res, _r(23.0)) is True  # scene moved


def test_blown_failure_holds_and_releases_on_scene_change() -> None:
    # Persistent glare: the oscillation exit holds the darkest usable
    # step AND defers with a baseline, so unchanged views don't re-run
    # the search — the blown-side thrash bound the audit demanded.
    rig = Rig(BLOWN, {-6: _r(160.0, clip=0.08), -7: _r(18.0)})

    res = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert res.deferred and res.median == 160.0
    held_view = _r(160.0, clip=0.08)  # usable, not in band — no re-run
    assert exposure.wants_retry(res, held_view) is False
    assert exposure.wants_retry(res, _r(120.0)) is True  # glare gone


def test_wants_retry_blown_truth_table() -> None:
    blown_view = _r(150.0, clip=0.3)
    hold = exposure.TuneResult("auto", None, False, "held", deferred=True, median=150.0)
    sentinel = exposure.TuneResult("auto", None, False, "crashed", deferred=True)

    assert exposure.wants_retry(None, blown_view) is True  # no hold: urgent
    assert exposure.wants_retry(hold, blown_view) is False  # unchanged scene
    assert exposure.wants_retry(hold, _r(180.0, clip=0.3)) is True  # moved
    assert exposure.wants_retry(sentinel, blown_view) is True  # blown stays urgent


def test_regression_saturated_medians_do_not_abort_darker_search() -> None:
    saturated = _r(255.0, clip=1.0)
    rig = Rig(saturated, {-6: saturated, -7: saturated, -8: GOOD})

    result = converge(rig.meter, rig.set_auto, rig.set_manual, start=-6)

    assert result.ok and result.exposure == -8
    assert rig.manual_calls == [-6, -7, -8]


def test_regression_stalled_usable_probe_is_kept_in_manual_mode() -> None:
    rig = Rig(BLOWN, {-6: BLOWN, -7: _r(149.0, clip=0.08)})

    result = converge(
        rig.meter, rig.set_auto, rig.set_manual, start=-6, prefer_auto=False
    )

    assert result.exposure == -7
    assert rig.manual_calls == [-6, -7, -7]


@pytest.mark.parametrize("failure_stage", ["write", "meter"])
@pytest.mark.parametrize("prefer_auto", [True, False])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_regression_interrupted_manual_tune_restores_configured_mode(
    failure_stage, prefer_auto, error_type
) -> None:
    rig = Rig(BLOWN, {})

    def set_manual(value):
        rig.set_manual(value)
        if failure_stage == "write":
            raise error_type("camera disconnected")

    def meter():
        if rig.mode == "manual":
            raise error_type("camera disconnected")
        return BLOWN

    with pytest.raises(error_type, match="camera disconnected"):
        converge(meter, rig.set_auto, set_manual, start=-6, prefer_auto=prefer_auto)

    assert rig.mode == ("auto" if prefer_auto else "manual")


def test_regression_tune_cleanup_failure_preserves_original_error() -> None:
    rig = Rig(BLOWN, {})
    attempts = []

    def set_auto():
        attempts.append(rig.mode)
        if rig.mode == "manual":
            raise OSError("cleanup also failed")
        rig.set_auto()

    def set_manual(value):
        rig.set_manual(value)
        raise RuntimeError("exposure write failed")

    with pytest.raises(RuntimeError, match="exposure write failed"):
        converge(rig.meter, set_auto, set_manual, start=-6)

    assert rig.manual_calls == [-6]
    assert attempts == ["auto", "manual"]


@given(
    start=st.integers(-50, 50),
    ceiling=st.integers(exposure.MIN_EXPOSURE, exposure.MAX_EXPOSURE),
    steps=st.integers(0, 10),
    prefer_auto=st.booleans(),
)
def test_converge_keeps_every_probe_and_hold_within_limits(
    start, ceiling, steps, prefer_auto
) -> None:
    dark = _r(5.0)
    rig = Rig(dark, dict.fromkeys(range(exposure.MIN_EXPOSURE, ceiling + 1), dark))

    result = converge(
        rig.meter,
        rig.set_auto,
        rig.set_manual,
        start=start,
        max_exposure=ceiling,
        max_steps=steps,
        prefer_auto=prefer_auto,
    )

    assert all(exposure.MIN_EXPOSURE <= value <= ceiling for value in rig.manual_calls)
    assert len(rig.manual_calls) <= steps + 1
    assert result.deferred
