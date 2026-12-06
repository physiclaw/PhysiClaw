"""Tune camera exposure using measured screen brightness.

Check the current frame first. If automatic exposure is allowed, give the
firmware a chance to settle before trying manual settings. Use the pixels
to judge each change because drivers can ignore or clamp exposure writes.

A failed search defers further tuning. When possible, measure a baseline
under the final setting so wants_retry can distinguish a scene change from
the effect of the last adjustment.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from physiclaw.core.vision.quality import (
    BLOWN_BLOB_COUNT,
    BLOWN_CLIP_PCT,
    CLIP_LUMA,
    WASHED_HIGHLIGHT_PCT,
    QualityReport,
)

log = logging.getLogger(__name__)

# On Windows at 4K, exposure changes appeared after 6–7 frames. Allow one
# in-flight read and two frames of margin.
SETTLE_FRAMES = 10

# Manual exposure uses log2 seconds on DirectShow and converts to 100 µs ticks
# on V4L2. Below about 4 ms, OLED dimming can cause banding. At −4 (62.5 ms),
# autofocus exceeded the two-second settling window, so require pinned focus.
MIN_EXPOSURE = -8
MAX_EXPOSURE = -4
MAX_STEPS = 6

# Limit exposure when autofocus needs the full frame rate.
UNPINNED_MAX_EXPOSURE = -5

# Leave headroom for highlights while allowing a few clipped pixels from sensor
# noise and bezel reflections.
TUNE_CLIP_PCT = 0.02

# An unlit screen cannot reveal whether the driver applied a change.
DARK_REFERENCE_LUMA = 15.0

# Compare against the failed tune under the same exposure. The delta must exceed
# static metering noise (about 2–3 luma).
RETRY_LUMA_DELTA = 5.0

# A tiny change between manual steps suggests ignored or clamped writes
# (opencv#9738). Skip the first comparison because a manual setting can
# legitimately match auto exposure.
LUMA_STALL_EPSILON = 3.0

# Stop metering when two readings agree or the sample budget runs out.
AE_SETTLE_METERS = 4
AE_SETTLE_TOLERANCE = 0.05


@dataclass(frozen=True)
class TuneResult:
    """Outcome of one convergence run — for the log, and for tests."""

    # An initial pass reports "auto" if it leaves settings untouched, even when
    # an earlier run set manual exposure.
    mode: Literal["auto", "manual"]
    exposure: int | None  # the held manual value; None in auto mode
    ok: bool  # True = final metered frame is in band
    detail: str  # human line for the tune log
    # After a failed search, defer until wants_retry detects a change.
    deferred: bool = False
    # Measure under restored exposure so future frames are comparable. Without a
    # baseline, defer dark frames but retry blown highlights.
    median: float | None = None


def _good(r: QualityReport) -> bool:
    """Return whether the frame meets the stricter tuning target.

    A readable frame can still exceed the tuning limit for clipped pixels.
    Bright text keeps a dark interface from counting as underexposed.
    """
    return not r.blown and r.clip_pct <= TUNE_CLIP_PCT and not r.dark


def _usable(r: QualityReport) -> bool:
    """Return whether the frame meets the fallback exposure limits."""
    return not r.blown and r.clip_pct <= BLOWN_CLIP_PCT and not r.dark


def is_reference(r: QualityReport) -> bool:
    """Whether the metered crop shows a lit screen at all — the gate on
    the stall check (a black screen can't move the meter no matter what
    the driver does, so "ignored or clamped writes" is only judgeable
    on a lit crop)."""
    return r.median_luma >= DARK_REFERENCE_LUMA


def wants_retry(last: TuneResult | None, r: QualityReport) -> bool:
    """Return whether the latest frame warrants another exposure check.

    Normally, only dark or overexposed frames trigger tuning. After a failed
    search, wait for a significant change in median brightness. Without a
    baseline, retry overexposure but defer dark frames.

    A frame that meets the tuning target prompts a final check to clear the
    deferral. A usable fallback that misses the target keeps the deferral.
    """
    bad = r.dark or r.blown
    if last is None or not last.deferred:
        return bad
    if not bad:
        return _good(r)
    if last.median is None:
        return r.blown
    return abs(r.median_luma - last.median) > RETRY_LUMA_DELTA


def _restored_median(meter: Callable[[], QualityReport | None]) -> float | None:
    """Measure a retry baseline under the final exposure setting.

    Measuring before the restore could mistake a change in exposure for a
    change in the scene.
    """
    r = _settled_meter(meter)
    return r.median_luma if r is not None else None


def _settled_meter(
    meter: Callable[[], QualityReport | None],
) -> QualityReport | None:
    """Read until two consecutive medians agree or the sample budget runs out.

    Return the last report, or None immediately if a read fails.
    """
    prev = meter()
    if prev is None:
        return None
    for _ in range(AE_SETTLE_METERS - 1):
        cur = meter()
        if cur is None:
            return None
        if abs(cur.median_luma - prev.median_luma) <= AE_SETTLE_TOLERANCE * max(
            prev.median_luma, 1.0
        ):
            return cur
        prev = cur
    return prev


def converge(
    meter: Callable[[], QualityReport | None],
    set_auto: Callable[[], None],
    set_manual: Callable[[int], None],
    *,
    start: int,
    max_steps: int = MAX_STEPS,
    prefer_auto: bool = True,
    max_exposure: int = MAX_EXPOSURE,
) -> TuneResult:
    """Check the current exposure and adjust it if necessary.

    Keep an acceptable setting. Otherwise retry automatic exposure when
    allowed, then probe manual settings. If the search oscillates between
    settings, keep the darkest usable probe when available.

    Args:
        meter: Reads a quality report or returns None if no frame is available.
        set_auto: Restores firmware control.
        set_manual: Applies an exposure in log2 seconds.
        start: Initial manual exposure, clamped to the allowed range.
        max_steps: Maximum number of manual probes.
        prefer_auto: Allows firmware control before and after manual probing.
        max_exposure: Brightest allowed setting. Use UNPINNED_MAX_EXPOSURE
            when autofocus needs the higher frame rate.

    Returns:
        A TuneResult describing the outcome. Unsuccessful searches defer
        retries. A missing initial frame leaves camera settings untouched.
    """
    r = meter()
    if r is None:
        return TuneResult(
            "auto", None, False, "no frame — exposure left as-is", deferred=True
        )
    if _good(r):
        return TuneResult(
            "auto",
            None,
            True,
            f"in band as-is (median {r.median_luma:.0f}, clip {r.clip_pct:.0%})",
        )

    if prefer_auto:
        set_auto()
        r = _settled_meter(meter)
        if r is None:
            return TuneResult(
                "auto", None, False, "no frame after AE re-assert", deferred=True
            )
        if _good(r):
            return TuneResult(
                "auto",
                None,
                True,
                f"recovered by AE re-assert (median {r.median_luma:.0f})",
            )

    # A native write may disable AE before raising, or the meter may fail
    # after a manual probe. Preserve the original failure after attempting
    # to restore firmware AE; a configured manual pin must stay manual.
    try:
        return _step_manual(
            meter,
            set_auto,
            set_manual,
            r,
            start=start,
            max_steps=max_steps,
            prefer_auto=prefer_auto,
            max_exposure=max_exposure,
        )
    except BaseException:
        if prefer_auto:
            try:
                set_auto()
            except Exception:
                log.warning("exposure rollback to auto failed", exc_info=True)
        raise


def _step_manual(
    meter: Callable[[], QualityReport | None],
    set_auto: Callable[[], None],
    set_manual: Callable[[int], None],
    initial: QualityReport,
    *,
    start: int,
    max_steps: int,
    prefer_auto: bool,
    max_exposure: int,
) -> TuneResult:
    """Probe bounded manual values, then hold a usable step or restore AE."""
    r: QualityReport | None = initial
    # Clamp the configured value before any manual write, including fallback.
    start = max(MIN_EXPOSURE, min(max_exposure, start))
    exp = start
    prev_luma = initial.median_luma
    last_dir = 0
    flips = 0
    best: int | None = None  # darkest usable exposure tried
    # After the loop, exp may be one step past the last tested value. Hold only
    # a measured exposure.
    probed = start
    reason = f"no progress within {max_steps} steps"
    for step in range(1, max_steps + 1):
        set_manual(exp)
        probed = exp
        r = meter()
        if r is None:
            reason = "meter lost frames mid-stepping"
            break
        if _good(r):
            return TuneResult(
                "manual",
                exp,
                True,
                f"converged at {exp} in {step} step(s) "
                f"(median {r.median_luma:.0f}, clip {r.clip_pct:.0%})",
            )
        if _usable(r) and (best is None or exp < best):
            best = exp
        # Save usable probes before checking for stalls. Only consecutive manual
        # readings from lit, unsaturated scenes can reveal a stalled driver.
        if (
            step > 1
            and is_reference(r)
            and max(prev_luma, r.median_luma) < CLIP_LUMA
            and abs(r.median_luma - prev_luma) < LUMA_STALL_EPSILON
        ):
            reason = (
                f"driver ignores or clamps exposure writes "
                f"(luma stuck ~{r.median_luma:.0f})"
            )
            break
        prev_luma = r.median_luma
        # Check the highlight fraction even below the clipping threshold.
        # Otherwise the next step could brighten an already washed-out frame.
        overexposed = (
            r.clip_pct > TUNE_CLIP_PCT
            or r.white_blobs >= BLOWN_BLOB_COUNT
            or r.highlight_pct >= WASHED_HIGHLIGHT_PCT
        )
        direction = -1 if overexposed else 1
        if last_dir and direction != last_dir:
            flips += 1
            if flips >= 2:
                if best is not None:
                    # Defer even with a usable fallback so persistent glare
                    # cannot trigger a full search on every frame.
                    set_manual(best)
                    return TuneResult(
                        "manual",
                        best,
                        False,
                        f"band between steps — held darkest usable {best}",
                        deferred=True,
                        median=_restored_median(meter),
                    )
                reason = "oscillating with no usable step"
                break
        last_dir = direction
        nxt = max(MIN_EXPOSURE, min(max_exposure, exp + direction))
        if nxt == exp:
            reason = f"exposure range exhausted at {exp}"
            break
        exp = nxt

    # Meter under the final setting so a change of exposure alone cannot
    # trigger another search.
    if r is not None and (r.dark or r.blown):
        state = "dark" if r.dark else "blown"
        reason += f"; crop still {state} (median {r.median_luma:.0f})"

    if not prefer_auto:
        # Stay in manual mode. If no probe was usable and the scene is still
        # dark, keep the last tested value instead of resetting to the start.
        if best is not None:
            value, held = best, "best manual"
        elif r is not None and r.dark:
            value, held = probed, "last probed"
        else:
            value, held = start, "manual start"
        set_manual(value)
        return TuneResult(
            "manual",
            value,
            False,
            f"{reason} — held {held} {value} (auto disabled in config)",
            deferred=True,
            median=_restored_median(meter),
        )
    set_auto()
    return TuneResult(
        "auto",
        None,
        False,
        f"{reason} — reverted to auto",
        deferred=True,
        median=_restored_median(meter),
    )
