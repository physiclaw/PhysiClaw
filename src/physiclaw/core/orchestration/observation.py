"""Capture camera views and report whether the screen changed after a gesture."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from physiclaw.common import verdict
from physiclaw.common.listing import KINDS, LISTING_HEADER, DetectionKinds, ElementKind
from physiclaw.core.hardware.frame_reader import PublishedFrame
from physiclaw.core.vision import quality
from physiclaw.core.vision.change import frames_changed
from physiclaw.core.vision.util import encode_view_jpeg

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViewResult:
    """A phone-screen image and its element listing, which may have zero rows."""

    jpeg: bytes
    listing: str
    observed_after: float | None = None
    warning: str | None = None
    detect: tuple[ElementKind, ...] = KINDS


@dataclass(frozen=True)
class GestureResult:
    """Action text and the optional view captured after the gesture.

    When available, the JPEG and listing come from the same frame used for
    the screen-change comparison. A rendering failure leaves both absent.
    """

    text: str
    jpeg: bytes | None = None
    listing: str | None = None
    observed_after: float | None = None
    warning: str | None = None
    detect: tuple[ElementKind, ...] = KINDS


@dataclass(frozen=True)
class Grab:
    """A captured frame, its quality report and its publication time.

    Missing frames have no report. A retune attempt can change exposure
    even if it fails, so exclude either outcome from comparisons.
    """

    frame: np.ndarray | None
    report: quality.QualityReport | None
    sharp: bool
    retuned: bool
    observed_after: float | None = None

    def comparable_to(self, other: Grab) -> bool:
        """Return whether both frames can support a screen-change comparison."""
        return all(
            grab.frame is not None
            and grab.report is not None
            and grab.sharp
            and not grab.retuned
            and not grab.report.dark
            and not grab.report.blown
            for grab in (self, other)
        )


class GestureObserver:
    """Capture the screen around a gesture and assess the resulting view.

    Peeks and gesture observations share a quality monitor so repeated camera
    problems contribute to the same warning history.
    """

    # Allow the display to settle after the stylus parks.
    GESTURE_SETTLE_SECONDS = 1.0
    # The first post-gesture capture has already waited. A peek has no initial delay.
    GRAB_BLUR_THRESHOLD = quality.BLUR_THRESHOLD
    GRAB_RETRY_SECONDS = 1.5
    PEEK_BLUR_THRESHOLD = quality.BLUR_THRESHOLD
    PEEK_RETRY_SECONDS = 2.0

    # A brightness change can outlast the settling delay. Clipping reached 70%
    # on a readable chat but only 48% on a washed-out home screen. Median
    # shifts stayed below 30 on the same page and reached about 180 across
    # dark and bright screens.
    FLIP_MEDIAN_DELTA = 100.0
    FLIP_SETTLE_SECONDS = 1.5

    def __init__(
        self,
        park: Callable[[], None],
        grab: Callable[[], PublishedFrame],
        detect: Callable[[np.ndarray, DetectionKinds], tuple[str, np.ndarray]],
        monitor: quality.QualityMonitor | None = None,
        on_quality: Callable[[quality.QualityReport, int], None] | None = None,
        fix_exposure: Callable[[], None] | None = None,
        needs_fix: Callable[[quality.QualityReport], bool] | None = None,
    ) -> None:
        self._park = park
        self._grab = grab  # cropped pixels and their host publication time
        self._detect = detect  # frame -> (element listing, annotated frame)
        self._quality = monitor if monitor is not None else quality.QualityMonitor()
        self._quality_notice: tuple[bool, bool, bool] | None = None
        self._on_quality = on_quality
        # Perception decides when to adjust exposure and how to apply it.
        self._fix_exposure = fix_exposure
        self._needs_fix = needs_fix if needs_fix is not None else lambda r: r.blown

    def _fix_exposure_grab(
        self, source: str, report: quality.QualityReport
    ) -> tuple[PublishedFrame | None, quality.QualityReport, bool]:
        """Attempt an exposure adjustment and capture a replacement frame.

        Return the sample, its quality report and whether adjustment was
        attempted. If there is no replacement sample, return the original
        report so the caller can keep the frame it describes.
        """
        if self._fix_exposure is None:
            return None, report, False
        cause = (
            "frame still blown after retry"
            if report.blown
            else "frame dark"
            if report.dark
            else "clearing a stale hold"
        )
        log.info(
            "%s: %s (clip %.0f%%, median %.0f) — tuning exposure before the view ships",
            source,
            cause,
            report.clip_pct * 100,
            report.median_luma,
        )
        try:
            self._fix_exposure()
            sample = self._grab()
            return sample, quality.assess(sample.frame), True
        except Exception:
            log.warning("inline exposure fix failed", exc_info=True)
            return None, report, True

    def observe_quality(
        self,
        source: str,
        report: quality.QualityReport,
        *,
        retuned: bool = False,
    ) -> str | None:
        """Update the quality history and return any warning for this view.

        Skip the background tuning callback if this capture already triggered
        an exposure adjustment.
        """
        try:
            warning = self._quality.observe(report)
        except Exception:
            log.exception("camera-quality check failed — skipping")
            return None
        if warning is not None:
            issues = (report.dark, report.blurry, report.blown)
            labels = [
                label
                for active, label in zip(
                    issues, ("dark", "blurry", "overexposed"), strict=True
                )
                if active
            ]
            log.log(
                logging.WARNING if issues != self._quality_notice else logging.DEBUG,
                "%s: %s",
                source,
                warning,
                extra={
                    "console_message": "Camera view "
                    + (", ".join(labels) or "unreliable")
                    + " — check focus and lighting in hardware setup"
                },
            )
            self._quality_notice = issues
        elif self._quality_notice is not None:
            self._quality_notice = None
            log.info("Camera view clear again", extra={"console": True})
        if self._on_quality is not None and not retuned:
            try:
                self._on_quality(report, self._quality.streak)
            except Exception:
                log.exception("quality-report callback failed — ignoring")
        return warning

    def _acquire_frame(self, source: str) -> Grab:
        """Capture and assess a frame for a peek or gesture.

        Retry a blurry or overexposed frame once after the configured delay.
        Keep the first capture if the retry fails. The exposure policy then
        decides whether to retune and capture again.

        The returned Grab pairs the frame with its report and publication time.
        Even a failed retune can affect brightness, so exclude retuned frames
        from change comparisons.
        """
        peek = source == "peek"
        threshold = self.PEEK_BLUR_THRESHOLD if peek else self.GRAB_BLUR_THRESHOLD
        retry_seconds = self.PEEK_RETRY_SECONDS if peek else self.GRAB_RETRY_SECONDS
        sample = self._grab()
        report = quality.assess(sample.frame)
        blurry = report.sharpness < threshold
        if blurry or report.blown:
            kind = "blurry" if blurry else "blown"
            if peek:
                log.debug(
                    "peek: %s frame (sharpness %.1f, clip %.0f%%) — retrying",
                    kind,
                    report.sharpness,
                    report.clip_pct * 100,
                )
            else:
                log.debug("gesture frame %s — waiting for AF/AE", kind)
            time.sleep(retry_seconds)
            try:
                retry = self._grab()
                retry_report = quality.assess(retry.frame)
            except Exception:
                log.warning(
                    "%s: retry failed; using the first capture", source, exc_info=True
                )
            else:
                sample, report = retry, retry_report
        retuned = False
        if self._needs_fix(report):
            fixed, report, retuned = self._fix_exposure_grab(source, report)
            if fixed is not None:
                sample = fixed
        return Grab(
            sample.frame,
            report,
            report.sharpness >= threshold,
            retuned,
            sample.published_at,
        )

    def peek_frame(self) -> Grab:
        """Park and capture a peek while the caller holds the rig lock.

        A parking error or failed initial capture propagates to the caller.
        """
        self._park()
        return self._acquire_frame("peek")

    def grab_screen(self, settle: float = 0.0) -> Grab:
        """Park and capture a gesture frame while the caller holds the rig lock.

        Wait ``settle`` seconds after parking. Return a grab with no frame if
        parking or capture raises an exception.
        """
        try:
            self._park()
            if settle:
                time.sleep(settle)
            grab = self._acquire_frame("gesture view")
            if not grab.sharp:
                log.debug("gesture frame blurry — verdict withheld")
            return grab
        except Exception:
            log.warning("screen frame grab failed", exc_info=True)
            return Grab(frame=None, report=None, sharp=False, retuned=False)

    def render_view(
        self, frame: np.ndarray, *, detect: DetectionKinds
    ) -> tuple[bytes, str]:
        """Return a JPEG and listing, annotating detected elements when requested."""
        listing = LISTING_HEADER
        if detect:
            listing, frame = self._detect(frame, detect)
        return encode_view_jpeg(frame), listing

    def _after_action(self, before: Grab) -> tuple[Grab, bool]:
        """Capture the final view, retrying once after a large brightness change.

        The flag is false if that retry fails. The earlier frame can still be
        displayed, but the transition makes its comparison unreliable.
        """
        after = self.grab_screen(settle=self.GESTURE_SETTLE_SECONDS)
        # A retune can cause a brightness jump even on a stationary screen.
        if before.report is None or after.report is None or after.retuned:
            return after, True
        delta = abs(after.report.median_luma - before.report.median_luma)
        if delta > self.FLIP_MEDIAN_DELTA:
            log.debug(
                "gesture view: screen flipped brightness (median %.0f → %.0f) "
                "— extra settle + regrab",
                before.report.median_luma,
                after.report.median_luma,
            )
            time.sleep(self.FLIP_SETTLE_SECONDS)
            retry = self.grab_screen()
            if retry.frame is None:
                # Keep the first view and its quality report, but withhold the change verdict.
                return after, False
            return retry, True
        return after, True

    def with_view(
        self, action: Callable[[], str], *, detect: DetectionKinds = KINDS
    ) -> GestureResult:
        """Run the action under the caller's rig lock and return its text and optional view.

        The final capture supplies the image, element listing and comparison
        with the initial capture. Rendering and comparison can fail independently.
        An exception from the action propagates to the caller.
        """
        before = self.grab_screen()
        result = action()
        after, settled = self._after_action(before)
        changed = None
        jpeg = listing = None
        warning = None
        if after.frame is not None:
            if settled and before.frame is not None and before.comparable_to(after):
                try:
                    changed = frames_changed(before.frame, after.frame)
                except Exception:
                    log.debug("screen-verdict diff failed", exc_info=True)
            try:
                jpeg, listing = self.render_view(after.frame, detect=detect)
            except Exception:
                log.warning("post-gesture view failed", exc_info=True)
            if after.report is not None:
                warning = self.observe_quality(
                    "gesture view", after.report, retuned=after.retuned
                )
        text = verdict.attach(result, changed)
        if warning is not None:
            # Keep warnings in the action text so the listing remains machine-readable.
            text = f"{text}\n{warning}"
        return GestureResult(
            text=text,
            jpeg=jpeg,
            listing=listing,
            observed_after=after.observed_after,
            warning=warning,
            detect=tuple(detect),
        )
