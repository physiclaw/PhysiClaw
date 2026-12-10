"""Detect possible notifications by comparing successive camera views.

Watch for content changes in the banner and lower screen, clear of the lock
screen clock. Compare dock colors with their recent average to spot a new
red badge. During work hours, prolonged inactivity also triggers a check-in.
"""

import datetime as dt
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np

from physiclaw.common.config import CONFIG
from physiclaw.core.vision.colors import hsv_mask
from physiclaw.core.vision.preprocess import grayscale, rectify_phone_screen, to_hsv

if TYPE_CHECKING:
    from physiclaw.core.calibration.transforms import ScreenTransforms

log = logging.getLogger(__name__)

# --- Detection thresholds ---
STD_INCREASE = CONFIG.vision.wake_std_increase
MEAN_INCREASE = CONFIG.vision.wake_mean_increase
# Compare the dock with its baseline so static red icons cancel out. The area
# threshold is low enough to detect small or dim badges.
BADGE_MIN_AREA = CONFIG.vision.badge_min_area
# White balance shifts red badges toward orange or pink across the hue boundary.
# Compare with the baseline to exclude static dock colors.
BADGE_HUE_RANGES = [
    (0, 25),
    (155, 180),
]  # red→orange (warm cast) and red→pink (cool cast)
BADGE_S_MIN = 70
BADGE_V_MIN = 70
# In dim rooms a screen waking produces a smaller absolute change. Scale the
# threshold down with brightness and average the zone to suppress sensor noise.
MEAN_RATIO = 0.20
REL_FLOOR = 6.0  # keeps the proportional threshold off ~0 on a near-black frame
# Dimming can briefly increase contrast. Ignore that rise if the zone also
# gets much darker.
MEAN_DROP_GUARD = 15.0

# --- EMA parameters ---
EMA_FAST = 1 - math.exp(-1 / 5)  # ~0.18, 5s memory
EMA_SLOW = 1 - math.exp(-1 / 20)  # ~0.05, 20s memory
EMA_STALE = 5.0  # re-init if no poll for this long (covers react cooldown)

# --- Idle fallback ---
IDLE_INTERVAL = 1800.0  # 30 min
WORK_HOURS = [(9, 12), (14, 17)]

# --- Screen zones (y0, y1); cropped full-width (x 0→1) ---
# Start the dock zone above the icons to cover badges on different iPhone models.
ZONES = [(0.0, 0.1), (0.5, 1.0), (0.80, 1.0)]


class _ContentChange(TypedDict):
    std_delta: float
    mean_delta: float
    mean_thr: float
    wake: bool


class _BadgeChange(TypedDict):
    warm_delta: int
    wake: bool


def _check_content(slow: np.ndarray, fast: np.ndarray) -> _ContentChange:
    """Compare brightness and contrast between the slow and fast averages.

    Use a lower brightness threshold in dim light. Ignore a contrast increase
    during a sharp drop in brightness, as the phone may just be locking.
    """
    sg, fg = grayscale(slow), grayscale(fast)
    s_mean = float(np.mean(sg))
    std_delta = round(float(np.std(fg)) - float(np.std(sg)), 1)
    mean_delta = round(float(np.mean(fg)) - s_mean, 1)
    mean_thr = min(MEAN_INCREASE, MEAN_RATIO * (s_mean + REL_FLOOR))
    std_wake = std_delta > STD_INCREASE and mean_delta > -MEAN_DROP_GUARD
    return {
        "std_delta": std_delta,
        "mean_delta": mean_delta,
        "mean_thr": round(mean_thr, 1),
        "wake": std_wake or mean_delta > mean_thr,
    }


def _check_badge(slow: np.ndarray, fast: np.ndarray) -> _BadgeChange:
    """Count newly visible warm-colored pixels in the dock relative to its baseline."""
    ranges = [
        ([lo, BADGE_S_MIN, BADGE_V_MIN], [hi, 255, 255]) for lo, hi in BADGE_HUE_RANGES
    ]

    def warm(f: np.ndarray) -> int:
        return int(np.count_nonzero(hsv_mask(to_hsv(f), ranges)))

    delta = warm(fast) - warm(slow)
    return {"warm_delta": delta, "wake": delta > BADGE_MIN_AREA}


def _ema_update(ema: np.ndarray, frame: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * frame.astype(np.float32) + (1 - alpha) * ema


# Badge area is measured in pixels. Cap high-resolution crops near the
# 1080p calibration scale (500–900 pixels across the phone) without
# enlarging smaller crops.
_ZONE_WORK_WIDTH = 900


def _crop_zones(
    frame: np.ndarray,
    transforms: "ScreenTransforms | None",
    screen_size: tuple[int, int] | None = None,
) -> list[np.ndarray] | None:
    """Slice the upright screen so tilt and mode changes preserve each zone."""
    if transforms is None:
        return None
    try:
        screen = rectify_phone_screen(
            frame,
            transforms.pct_to_cam,
            transforms.cam_size,
            screen_size,
            max_width=_ZONE_WORK_WIDTH,
        )
    except ValueError:
        # No trustworthy zones until the current camera geometry is calibrated.
        return None
    height = screen.shape[0]
    return [
        screen[math.floor(y0 * height) : math.ceil(y1 * height)] for y0, y1 in ZONES
    ]


class WakeDecision(TypedDict):
    wake: bool
    reason: str
    banner: NotRequired[_ContentChange]
    bottom: NotRequired[_ContentChange]
    dock: NotRequired[_BadgeChange]


class Watchdog:
    """Track changes between camera frames sampled about once per second."""

    def __init__(self) -> None:
        # Fast and slow averages for the banner and bottom zones.
        self._ema: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
        self._zone_shapes: tuple[tuple[int, ...], ...] = ()
        self._poll_time = 0.0
        self._last_wake = time.monotonic()
        self._lock = threading.Lock()

    def poll(
        self,
        frame: np.ndarray,
        transforms: "ScreenTransforms | None",
        screen_size: tuple[int, int] | None = None,
    ) -> WakeDecision:
        """Return a wake decision and its reason for the current frame.

        Zone measurements are available once a baseline exists. Missing calibration,
        changed crop dimensions or a long gap between polls can leave them absent.
        """
        crops = _crop_zones(frame, transforms, screen_size)
        if crops is None:
            return {"wake": False, "reason": ""}
        banner, bottom, dock = crops
        content = (banner, bottom)
        zone_shapes = tuple(crop.shape for crop in crops)
        now = time.monotonic()

        with self._lock:
            if (
                self._ema is None
                or (now - self._poll_time) > EMA_STALE
                or self._zone_shapes != zone_shapes
            ):
                self._ema = tuple(
                    (c.astype(np.float32), c.astype(np.float32)) for c in content
                )
                self._zone_shapes = zone_shapes
                self._poll_time = now
                self._last_wake = now
                return {"wake": False, "reason": "ema initialized"}

            self._ema = tuple(
                (_ema_update(f, c, EMA_FAST), _ema_update(s, c, EMA_SLOW))
                for (f, s), c in zip(self._ema, content, strict=True)
            )
            self._poll_time = now
            ema = self._ema

        (banner_fast, banner_slow), (bottom_fast, bottom_slow) = ema
        banner_d = _check_content(
            banner_slow.astype(np.uint8), banner_fast.astype(np.uint8)
        )
        bottom_baseline = bottom_slow.astype(np.uint8)
        bottom_d = _check_content(bottom_baseline, bottom_fast.astype(np.uint8))
        # The dock is the last rows of the bottom zone. Compare its raw pixels
        # to those baseline rows so a badge is visible on the first poll.
        dock_d = _check_badge(bottom_baseline[-dock.shape[0] :], dock)

        reason = ""
        if banner_d["wake"]:
            reason = "notification banner appeared at top of screen"
        elif bottom_d["wake"]:
            reason = "screen content changed in lower half"
        elif dock_d["wake"]:
            reason = "new red badge appeared on dock app"

        with self._lock:
            if not reason and self._is_idle(now):
                reason = "idle check-in (no wake for 30+ min)"
            if reason:
                self._last_wake = now

        if reason:
            # Keep the zone measurements so wake thresholds can be checked against real views.
            log.info(
                "watchdog WAKE — %s | banner=%s bottom=%s dock=%s",
                reason,
                banner_d,
                bottom_d,
                dock_d,
            )

        return {
            "wake": bool(reason),
            "reason": reason,
            "banner": banner_d,
            "bottom": bottom_d,
            "dock": dock_d,
        }

    def _is_idle(self, now: float) -> bool:
        """Idle fallback. Caller must hold lock."""
        hour = dt.datetime.now().hour
        if not any(s <= hour < e for s, e in WORK_HOURS):
            return False
        return now - self._last_wake >= IDLE_INTERVAL
