"""Measure and verify a manual lens position during camera calibration.

``search`` samples the device's focus range, then reapplies the best
candidate to check that it stays sharp. Camera mapping can continue
without a saved focus position if the search rejects the candidate.
``lock`` checks whether a lens that has already autofocused can hold
its current position.
"""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from physiclaw.common.logger.evidence import record_event
from physiclaw.core.vision.quality import BLUR_THRESHOLD

log = logging.getLogger(__name__)

# Camera mapping waits for this many new frames before measuring sharpness.
SETTLE_FRAMES = 5

# Maximum readings while waiting for autofocus to settle before a freeze.
CONFIRM_METERS = 4

# Limit the sweep so the setup request has time for confirmation and grid detection.
SEARCH_SECONDS = 35.0
SEARCH_SAMPLES = 64
SEARCH_MIN_GAIN = 1.5
# The lens-response check and final verification share a deadline.
# The reserve leaves time for both when the sweep uses its full budget.
SEARCH_CONFIRM_SECONDS = 20.0
SEARCH_CONFIRM_RESERVE_SECONDS = 8.0
SEARCH_CONFIRM_METERS = 8
SEARCH_MIN_PEAK_RATIO = 0.8
SEARCH_REQUIRED_CONSECUTIVE = 2


def search(
    bounds: tuple[int, int, int],
    meter: Callable[[], float | None],
    apply: Callable[[float], bool],
    unfreeze: Callable[[], None],
) -> float | None:
    """Return a verified focus position in device units, or None if the search is rejected.

    ``bounds`` gives the minimum, maximum and step size. Start with autofocus
    enabled. Invalid bounds leave the lens untouched. With valid bounds, an
    unsuccessful search requests autofocus again. Unexpected driver errors
    and interruptions propagate after cleanup.
    """
    low, high, step = bounds
    thresholds = {
        "minimum_sharpness": BLUR_THRESHOLD,
        "minimum_lens_response_gain": SEARCH_MIN_GAIN,
        "minimum_peak_ratio": SEARCH_MIN_PEAK_RATIO,
        "required_consecutive": SEARCH_REQUIRED_CONSECUTIVE,
        "maximum_confirmation_reads": SEARCH_CONFIRM_METERS,
    }
    total_seconds = SEARCH_SECONDS + SEARCH_CONFIRM_RESERVE_SECONDS
    search_settings = {
        "bounds": bounds,
        "position_units": "device_control_units",
        "thresholds": thresholds,
        "timeout_seconds": total_seconds,
        "sweep_timeout_seconds": SEARCH_SECONDS,
        "confirmation_timeout_seconds": SEARCH_CONFIRM_SECONDS,
        "confirmation_reserve_seconds": SEARCH_CONFIRM_RESERVE_SECONDS,
        "maximum_search_samples": SEARCH_SAMPLES,
    }
    record_event("camera.focus_search_started", **search_settings)
    if low < 0 or high < low or step <= 0:
        record_event(
            "camera.focus_search_result",
            summarize=True,
            status="failed",
            reason="invalid_focus_bounds",
            **search_settings,
        )
        return None
    run = _FocusSearch(bounds, meter, apply)
    error: dict[str, str] = {}
    selected = None
    try:
        best = run.sweep()
        selected = run.verify(best, thresholds, run.started + total_seconds)
        reason = "verified_peak"
        log.info(
            "Manual focus calibrated @ %g (peak sharpness %.0f)",
            selected,
            run.scores[best],
        )
        return selected
    except _FocusRejected as exc:
        reason = str(exc)
        return None
    except BaseException as exc:
        error = {"exception_type": type(exc).__name__, "message": str(exc)}
        reason = "exception" if isinstance(exc, Exception) else "interrupted"
        raise
    finally:
        rollback: dict[str, bool | str] = {"requested": selected is None}
        if selected is None:
            try:
                unfreeze()
                rollback["call_succeeded"] = True
            except Exception as exc:
                rollback.update(call_succeeded=False, message=str(exc))
                log.warning("focus search rollback to autofocus failed", exc_info=True)
        record_event(
            "camera.focus_search_result",
            summarize=True,
            status="succeeded" if selected is not None else "failed",
            reason=reason,
            **search_settings,
            phase=run.phase,
            attempted_position=run.position,
            selected_position=selected,
            peak_sample=run.peak_sample,
            worst_sample=run.worst_sample,
            last_sample=run.last_sample,
            response_samples=run.response_samples,
            verification_samples=run.verification_samples,
            search_samples=run.samples,
            elapsed_ms=round((time.monotonic() - run.started) * 1000),
            autofocus_restore=rollback,
            **error,
        )


class _FocusRejected(Exception):
    """An expected search failure. Its message is the recorded reason code."""


class _FocusSearch:
    """Measurements and evidence for one calibration, indexed by device step."""

    def __init__(
        self,
        bounds: tuple[int, int, int],
        meter: Callable[[], float | None],
        apply: Callable[[float], bool],
    ) -> None:
        self.low, high, self.step = bounds
        self.last = (high - self.low) // self.step
        self.meter = meter
        self.apply = apply
        self.started = time.monotonic()
        self.sweep_deadline = self.started + SEARCH_SECONDS
        self.scores: dict[int, float] = {}
        self.observations: dict[int, dict[str, object]] = {}
        self.peak_sample: dict[str, object] | None = None
        self.worst_sample: dict[str, object] | None = None
        self.last_sample: dict[str, object] | None = None
        self.verification_samples: list[dict[str, object]] = []
        self.response_samples: list[dict[str, object]] = []
        self.samples = 0
        self.reads = 0
        self.search_pass = 0
        self.phase = "coarse"
        self.position: float | None = None

    def _move(self, point: int) -> float:
        self.position = float(self.low + point * self.step)
        if not self.apply(self.position):
            raise _FocusRejected("driver_rejected_focus")
        return self.position

    def _read(self, deadline: float) -> tuple[float, dict[str, object]]:
        """Return a sharpness reading and its evidence. Keep failed readings for diagnostics."""
        if time.monotonic() >= deadline:
            raise _FocusRejected("deadline_exceeded")
        score = self.meter()
        self.reads += 1
        sample = {
            "sample": self.reads,
            "phase": self.phase,
            "search_pass": self.search_pass,
            "position": self.position,
            "sharpness": score,
        }
        reference = record_event(
            "camera.focus_sample",
            **sample,
            **({"frame_id": None, "input_artifact_id": None} if score is None else {}),
        )
        self.last_sample = {**sample, **(reference or {})}
        if score is None:
            raise _FocusRejected("measurement_unavailable")
        if not math.isfinite(score):
            raise _FocusRejected("invalid_sharpness")
        if time.monotonic() >= deadline:
            raise _FocusRejected("deadline_exceeded")
        return score, self.last_sample

    def _measure_pass(self, points: list[int], stride: int) -> int:
        self.search_pass += 1
        self.phase = "coarse" if self.search_pass == 1 else "refinement"
        for point in points:
            if self.samples >= SEARCH_SAMPLES:
                raise _FocusRejected("sample_budget_exhausted")
            if time.monotonic() >= self.sweep_deadline:
                raise _FocusRejected("deadline_exceeded")
            self._move(point)
            self.scores[point], self.observations[point] = self._read(
                self.sweep_deadline
            )
            self.samples += 1

        # Compare this pass only. Exposure may have changed since the last pass.
        best = max(points, key=self.scores.__getitem__)
        self.peak_sample = self.observations[best]
        record_event(
            "camera.focus_pass",
            phase=self.phase,
            search_pass=self.search_pass,
            stride=self.step * stride,
            compared_samples=[self.observations[point] for point in points],
            peak_sample=self.peak_sample,
            comparison="current_pass_only",
        )
        return best

    def sweep(self) -> int:
        """Start with at most 17 points, then narrow the grid around each peak."""
        stride = max(1, math.ceil(self.last / 16))
        points = [*range(0, self.last, stride), self.last]
        pass_start = time.monotonic()
        best = self._measure_pass(points, stride)
        while stride > 1:
            seconds_per_point = (time.monotonic() - pass_start) / len(points)
            left, right = max(0, best - stride), min(self.last, best + stride)
            stride = max(1, stride // 4)
            points = [*range(left, right, stride), right]
            pass_start = time.monotonic()
            estimated_seconds = len(points) * seconds_per_point
            # After one refinement, keep the last complete pass if another won't fit.
            if self.search_pass >= 2 and (
                self.samples + len(points) > SEARCH_SAMPLES
                or pass_start + estimated_seconds >= self.sweep_deadline
            ):
                record_event(
                    "camera.focus_refinement_limited", search_pass=self.search_pass
                )
                break
            best = self._measure_pass(points, stride)
        return best

    def _confirm(
        self,
        deadline: float,
        accept: Callable[[float], bool],
        *,
        consecutive: int,
        checks: list[dict[str, object]],
        failure: str,
    ) -> None:
        agreed = 0
        for _ in range(SEARCH_CONFIRM_METERS):
            score, sample = self._read(deadline)
            accepted = accept(score)
            agreed = agreed + 1 if accepted else 0
            check = {
                **sample,
                "accepted": accepted,
                "consecutive": agreed,
            }
            checks.append(check)
            record_event(
                "camera.focus_check", sample=check, required_consecutive=consecutive
            )
            if agreed == consecutive:
                return
        raise _FocusRejected(failure)

    def verify(self, best: int, thresholds: dict[str, float], deadline: float) -> float:
        """Reapply the best position and verify sharpness within the confirmation deadline."""
        peak = self.scores[best]
        if peak < BLUR_THRESHOLD:
            raise _FocusRejected("peak_below_minimum_sharpness")
        sweep_finished = time.monotonic()
        if sweep_finished >= self.sweep_deadline:
            raise _FocusRejected("deadline_exceeded")
        confirm_deadline = min(sweep_finished + SEARCH_CONFIRM_SECONDS, deadline)
        minimum = max(BLUR_THRESHOLD, peak * SEARCH_MIN_PEAK_RATIO)
        thresholds["verification_minimum_sharpness"] = minimum
        thresholds["response_maximum_sharpness"] = peak / SEARCH_MIN_GAIN

        # Exposure changes also affect sharpness. Recheck the lowest-scoring position.
        if len(self.scores) > 1:
            self.phase = "lens_response"
            worst = min(self.scores, key=self.scores.__getitem__)
            self.worst_sample = self.observations[worst]
            if peak < self.scores[worst] * SEARCH_MIN_GAIN:
                raise _FocusRejected("insufficient_lens_response")
            self._move(worst)
            self._confirm(
                confirm_deadline,
                lambda score: peak >= score * SEARCH_MIN_GAIN,
                consecutive=1,
                checks=self.response_samples,
                failure="lens_response_not_reproduced",
            )

        self.phase = "verification"
        value = self._move(best)
        self._confirm(
            confirm_deadline,
            lambda score: score >= minimum,
            consecutive=SEARCH_REQUIRED_CONSECUTIVE,
            checks=self.verification_samples,
            failure="verification_not_stable",
        )
        return value


@dataclass(frozen=True)
class LockResult:
    """Result of freezing autofocus, with a diagnostic message for the caller."""

    locked: bool  # The driver accepted the freeze and the next reading was sharp.
    detail: str


def lock(
    meter: Callable[[], float | None],
    freeze: Callable[[], bool],
    unfreeze: Callable[[], None],
) -> LockResult:
    """Freeze the current lens position after two consecutive sharp readings.

    The caller must first request autofocus and clear any saved focus position.
    After a freeze attempt, a refused write, a poor verification reading or an
    interruption triggers a best-effort request to restore autofocus.
    """
    prev: float | None = None
    for _ in range(CONFIRM_METERS):
        cur = meter()
        if cur is None:
            return LockResult(False, "no frame — no focus lock attempted")
        if not math.isfinite(cur):
            return LockResult(False, "invalid sharpness — no focus lock attempted")
        if prev is not None and prev >= BLUR_THRESHOLD and cur >= BLUR_THRESHOLD:
            break
        prev = cur
    else:
        if prev is None:
            return LockResult(False, "no frame — no focus lock attempted")
        return LockResult(
            False,
            f"scene did not stay sharp (last {prev:.0f}, threshold "
            f"{BLUR_THRESHOLD:.0f}) — no converged focus to freeze",
        )
    locked = False
    try:
        if not freeze():
            return LockResult(
                False, "driver refused the focus lock — autofocus requested"
            )
        after = meter()
        if after is None or not math.isfinite(after) or after < BLUR_THRESHOLD:
            got = "no frame" if after is None else f"sharpness {after:.0f}"
            return LockResult(False, f"frozen frame soft ({got}) — autofocus requested")
        locked = True
        return LockResult(True, f"focus locked (sharpness {after:.0f})")
    finally:
        # A freeze can disable AF before its absolute-position write fails.
        # Restore it on refusal, failed verification, or interruption alike.
        if not locked:
            try:
                unfreeze()
            except Exception:
                log.warning("focus rollback to autofocus failed", exc_info=True)
