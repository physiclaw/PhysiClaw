"""Shared calibration helpers for grid targets, prerequisites and stylus taps.

Arm calibration and camera mapping enumerate targets in the same row-major
order so each measurement is paired with the correct screen position.
"""

import logging
import time
from collections.abc import Iterator

from physiclaw.common.logger.evidence import record_event
from physiclaw.core.bridge import CalibrationState
from physiclaw.core.bridge.calib import Touch
from physiclaw.core.geometry import ViewportShift
from physiclaw.core.hardware.arm import StylusArm

log = logging.getLogger(__name__)


class PreconditionError(RuntimeError):
    """A setup prerequisite is missing. Calibration handlers report HTTP 409."""


def require_viewport_shift(cal: CalibrationState) -> ViewportShift:
    """Require the offset that maps a viewport position to the screenshot."""
    shift = cal.viewport_shift
    if shift is None:
        raise PreconditionError(
            "Viewport shift not measured — run the pre-cal step first"
        )
    return shift


def require_screen_dimension(cal: CalibrationState) -> None:
    """Require the phone dimensions before converting viewport coordinates."""
    if cal.screen_dimension is None:
        raise PreconditionError(
            "Screen dimension not received — open /bridge on the phone first"
        )


# Slightly longer than a normal tap so flaky first contacts still register
# during calibration probing.
CAL_STRIKE_DURATION = 0.15


def grid_positions(cal: "CalibrationState") -> Iterator[tuple[float, float]]:
    """Yield each target as (column, row) in normalized viewport coordinates, row by row."""
    for row in cal.GRID_ROWS_PCT:
        for col in cal.GRID_COLS_PCT:
            yield col, row


def screen_target(cal: CalibrationState, vx: float, vy: float) -> tuple[float, float]:
    """Map a viewport calibration target onto the physical screenshot."""
    x, y = cal.viewport_pct_to_screenshot_pct(vx, vy)
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise PreconditionError(
            "Calibration target is outside the phone screen — remeasure the viewport shift"
        )
    return x, y


def _tap_once(arm: StylusArm) -> None:
    """Single calibration tap: fire the solenoid for CAL_STRIKE_DURATION."""
    arm.tap(duration=CAL_STRIKE_DURATION)


def _tap_and_read(
    arm: StylusArm,
    cal: CalibrationState,
    gx: float,
    gy: float,
    max_retries: int = 3,
) -> Touch | None:
    """Move to the arm coordinates in millimeters and return the last touch reported for a tap.

    Discard old events before each attempt. If the phone reports no touch,
    retry at the same position up to ``max_retries`` times, then return None.
    """
    arm.rapid_to(gx, gy)
    arm.wait_idle()
    for attempt in range(max_retries + 1):
        discarded = cal.flush_touches()
        record_event(
            "arm.tap_requested",
            arm_mm=[gx, gy],
            tap_attempt=attempt + 1,
            max_attempts=max_retries + 1,
            discarded_touches=discarded,
            strike_seconds=CAL_STRIKE_DURATION,
        )
        _tap_once(arm)
        time.sleep(0.3)
        got = cal.flush_touches()
        record_event(
            "arm.tap_observed",
            arm_mm=[gx, gy],
            tap_attempt=attempt + 1,
            touches=got,
            status="received" if got else "no_touch",
        )
        if got:
            return got[-1]
        if attempt < max_retries:
            log.warning(
                f"    tap at arm ({gx:.1f}, {gy:.1f})mm: missed, "
                f"retry {attempt + 1}/{max_retries}"
            )
    log.warning(
        f"    tap at arm ({gx:.1f}, {gy:.1f})mm: FAILED after {max_retries} retries"
    )
    return None
