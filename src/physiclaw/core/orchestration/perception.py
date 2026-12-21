"""Coordinate camera capture, screen detection and exposure tuning for one rig.

The gesture API uses the same calibrated screen crop for its images,
element listings and exposure measurements.
"""

import logging
import threading
import time
from collections.abc import Callable
from functools import cached_property

import numpy as np

from physiclaw.common.bbox import bbox_on_screen
from physiclaw.common.config import CONFIG
from physiclaw.common.listing import KINDS, DetectionKinds, format_elements
from physiclaw.core.hardware import exposure
from physiclaw.core.hardware.frame_reader import PublishedFrame
from physiclaw.core.orchestration.rig import HardwareRig
from physiclaw.core.vision import quality
from physiclaw.core.vision.icon_detect import IconDetector
from physiclaw.core.vision.keypad import KeypadLabel, find_numpad_digit
from physiclaw.core.vision.ocr import OCRReader
from physiclaw.core.vision.preprocess import rectify_phone_screen
from physiclaw.core.vision.ui_elements import detect_ui_elements
from physiclaw.core.vision.util import normalized_bbox
from physiclaw.core.vision.watchdog import WakeDecision, Watchdog

log = logging.getLogger(__name__)


class Perception:
    """Capture and interpret screen views using the devices owned by the rig."""

    # Delay before a scheduled settle task (exposure re-tune) contends
    # for the hardware: the view that triggered it still holds the rig
    # lock while its gesture finishes parking.
    RETUNE_DELAY_SECONDS = 2.0

    # Spacing between keypad-detection OCR passes. The first pass is
    # immediate — the keypad may already be up and is short-lived — then
    # after each miss the poll waits this long and tries again.
    NUMPAD_OCR_INTERVAL_SECONDS = 1.0

    # Large keypad digits survive aggressive downscaling. Faster OCR leaves more
    # polling attempts before the keypad disappears.
    NUMPAD_OCR_MAX_EDGE = 900

    def __init__(self, rig: HardwareRig) -> None:
        self._rig = rig
        # Serialize first-use model construction (the watch route and a
        # concurrent tool op could otherwise double-load a heavy model).
        # One lock per detector so loading one model never blocks a
        # caller that wants the other, already-cached one.
        self._ocr_init_lock = threading.Lock()
        self._icon_init_lock = threading.Lock()
        self._ocr_reader: OCRReader | None = None
        self._icon_detector: IconDetector | None = None
        self._watchdog = Watchdog()
        self._last_tune: exposure.TuneResult | None = None
        # Single-flight guard for the background re-tune.
        self._pending_lock = threading.Lock()
        self._retune_pending: object | None = None

    # ─── Lazy detectors ───────────────────────────────────────

    def ocr_reader(self) -> OCRReader:
        """Return the shared OCR reader, creating it on first use."""
        if self._ocr_reader is None:
            with self._ocr_init_lock:
                if self._ocr_reader is None:
                    self._ocr_reader = OCRReader()
        return self._ocr_reader

    def icon_detector(self) -> IconDetector:
        """Return the shared icon detector, creating it on first use."""
        if self._icon_detector is None:
            with self._icon_init_lock:
                if self._icon_detector is None:
                    self._icon_detector = IconDetector()
        return self._icon_detector

    # ─── Frame acquisition ────────────────────────────────────

    def camera_view(self) -> np.ndarray:
        """Capture a frame from the overhead camera. Returns BGR numpy array.

        Takes the frame as-is — the stylus may be visible.
        Call rig.park() first if an unobstructed view is needed.
        Frame is already rotated to portrait by the camera.
        """
        frame = self._rig.require_cam().snapshot()
        if frame is None:
            raise RuntimeError("Camera capture failed")
        return frame

    def cropped_snapshot(self) -> PublishedFrame:
        """An upright phone-screen image with the source frame's publication time."""
        sample = self._rig.require_cam().snapshot_with_time()
        if sample is None:
            raise RuntimeError("Camera capture failed")
        return sample._replace(frame=self._screen_view(sample.frame))

    def _screen_view(self, frame: np.ndarray) -> np.ndarray:
        """The same screen pixels for detection, gesture verdicts and exposure."""
        transforms = self._rig.require_transforms()
        return rectify_phone_screen(
            frame,
            transforms.pct_to_cam,
            transforms.cam_size,
            self._rig.calibration.screenshot_size,
        )

    # ─── Detection ────────────────────────────────────────────

    @cached_property
    def _view_ocr_reader(self) -> OCRReader | None:
        """Views can skip a broken OCR installation. Keypad reads require it."""
        try:
            return self.ocr_reader()
        except Exception as ex:
            log.warning(
                "OCR reader unavailable: %s",
                ex,
                exc_info=True,
                extra={
                    "console_message": "Screen text unavailable — check the vision installation"
                },
            )
            return None

    def detect(
        self, frame: np.ndarray, kinds: DetectionKinds = KINDS
    ) -> tuple[str, np.ndarray]:
        """Run selected detectors on an image already in normalized screen space."""
        reader = self._view_ocr_reader if "text" in kinds else None
        if reader is None:
            kinds = tuple(kind for kind in kinds if kind != "text")
        elements, annotated = detect_ui_elements(
            frame,
            detect=kinds,
            load_icon_detector=self.icon_detector,
            ocr_reader=reader,
        )
        return format_elements(e.to_element() for e in elements), annotated

    def _ocr_elements(
        self, frame: np.ndarray, max_edge: int | None = None
    ) -> list[KeypadLabel]:
        """Read keypad labels in the same upright screen coordinates used by tap."""
        screen = self._screen_view(frame)
        h, w = screen.shape[:2]
        elements: list[KeypadLabel] = []
        for result in self.ocr_reader().read(screen, max_edge=max_edge):
            box = normalized_bbox(result.bbox, w, h)
            if bbox_on_screen(box):
                elements.append({"label": result.text, "bbox": box})
        return elements

    def wait_for_numpad_digit(
        self, digit: str, timeout: float = 10.0
    ) -> list[float] | None:
        """Return the keypad digit's screen box, or None if it is not found.

        The caller holds the rig lock. Park and try OCR immediately because the
        keypad may disappear. The timeout limits retries after the first attempt.
        """
        self._rig.assert_locked()
        self._rig.park()
        start = time.monotonic()
        deadline = start + timeout
        ocr_passes = 0
        while ocr_passes == 0 or time.monotonic() < deadline:
            grab_start = time.monotonic()
            frame = self.camera_view()
            ocr_start = time.monotonic()
            if ocr_passes and ocr_start >= deadline:
                break
            elements = self._ocr_elements(frame, max_edge=self.NUMPAD_OCR_MAX_EDGE)
            bbox = find_numpad_digit(elements, digit)
            # Grid inference can extrapolate beyond the screen even when
            # every OCR input box was in bounds. Never hand that to the arm.
            if bbox is not None and not bbox_on_screen(bbox):
                bbox = None
            ocr_passes += 1
            now = time.monotonic()
            log.debug(
                "numpad poll #%d @%.1fs: grab %.2fs, ocr %.2fs, %d text elems — %s",
                ocr_passes,
                grab_start - start,
                ocr_start - grab_start,
                now - ocr_start,
                len(elements),
                "found" if bbox is not None else "miss",
            )
            if bbox is not None:
                log.info(
                    "numpad digit %r found in %.1fs (%d OCR pass(es))",
                    digit,
                    time.monotonic() - start,
                    ocr_passes,
                )
                return bbox
            if now >= deadline:
                break
            time.sleep(min(self.NUMPAD_OCR_INTERVAL_SECONDS, deadline - now))
        log.info(
            "numpad digit %r not found — gave up after %.1fs (%d OCR pass(es))",
            digit,
            time.monotonic() - start,
            ocr_passes,
        )
        return None

    # ─── Watchdog ────────────────────────────────────────────

    def watch(self) -> WakeDecision:
        """Poll the camera for wake events. Returns ``{"wake": bool, "reason": str}``."""
        with self._rig.engaged():
            frame = self._rig.require_cam().peek()
            if frame is None:
                return {"wake": False, "reason": ""}
            return self._watchdog.poll(
                frame,
                self._rig.require_transforms(),
                self._rig.calibration.screenshot_size,
            )

    # ─── Camera settle (exposure tune) ───────────────────────

    def _screen_crop(self) -> np.ndarray | None:
        """Wait for new frames and return the screen crop for exposure measurement, or None."""
        cam = self._rig.cam
        if cam is None or not self._rig.calibration.transforms_ready:
            return None
        if not cam.wait_frames(exposure.SETTLE_FRAMES, timeout=5.0):
            return None
        frame = cam.peek()
        if frame is None:
            return None
        return self._screen_view(frame)

    def _with_rig_parked(self, name: str, body: Callable[[], object]) -> bool:
        """Acquire the rig, request parking and run the callback under the lock.

        Return False if the rig is busy or parking or the callback raises.
        """
        try:
            self._rig.acquire()
        except RuntimeError:
            log.info("%s: hardware busy — skipped", name)
            return False
        try:
            self._rig.park()
            body()
            return True
        except Exception:
            log.exception("%s: failed — leaving camera as-is", name)
            return False
        finally:
            self._rig.release()

    def settle_camera(self) -> None:
        """Attempt to tune exposure while the rig is idle."""
        self.tune_exposure()

    def tune_exposure(self) -> None:
        """Tune exposure on the screen crop if the rig is idle and the camera supports adjustment."""
        cam, t = self._rig.cam, self._rig.transforms
        if cam is None or t is None or not cam.exposure_tunable:
            return
        self._with_rig_parked("exposure tune", self.tune_now)

    def tune_now(self) -> None:
        """Measure and adjust exposure with the rig locked and the stylus parked.

        Readiness checks and gesture captures use this when they already own the
        lock. Skip the adjustment when calibration or camera controls are unavailable.
        """
        self._rig.assert_locked()
        cam, t = self._rig.cam, self._rig.transforms
        if cam is None or t is None or not cam.exposure_tunable:
            return
        # Include frame waits in the time spent tuning during a capture.
        started = time.monotonic()
        try:

            def meter() -> quality.QualityReport | None:
                crop = self._screen_crop()
                return None if crop is None else quality.assess(crop)

            result = exposure.converge(
                meter,
                cam.set_auto_exposure,
                cam.set_manual_exposure,
                start=CONFIG.camera.exposure,
                prefer_auto=CONFIG.camera.auto_exposure,
                # The -4 ceiling costs ~16fps — affordable only under a
                # pinned lens; live AF hunts outlive the view settle
                # there (measured), so unpinned rigs keep the old -5.
                max_exposure=(
                    exposure.MAX_EXPOSURE
                    if cam.focus_pinned
                    else exposure.UNPINNED_MAX_EXPOSURE
                ),
            )
            self._last_tune = result
            log.info(
                "exposure tune: %s (%.2fs)", result.detail, time.monotonic() - started
            )
        except Exception:
            log.exception(
                "exposure tune failed after %.2fs — leaving camera as-is",
                time.monotonic() - started,
            )
            # Record a deferred sentinel: without a result the hold
            # has no state, and a flaky camera on a dark scene would
            # re-fire the multi-second tune on every judged view. No
            # baseline → dark views hold, blown views stay urgent, and
            # the first in-band view clears it.
            self._last_tune = exposure.TuneResult(
                "auto",
                None,
                False,
                "tune crashed — holding until the scene changes",
                deferred=True,
            )

    def needs_inline_fix(self, report: quality.QualityReport) -> bool:
        """Return whether the camera supports tuning and the last result warrants another attempt."""
        cam = self._rig.cam
        if cam is None or not cam.exposure_tunable:
            return False
        return exposure.wants_retry(self._last_tune, report)

    def on_quality_report(self, report: quality.QualityReport, streak: int) -> None:
        """Schedule a background exposure check if the reported view warrants one."""
        if self.needs_inline_fix(report):
            if report.blown:
                self._schedule_retune(
                    f"washed-out view ({report.clip_pct:.0%} clipped, "
                    f"{report.highlight_pct:.0%} highlights, longest warning streak {streak})"
                )
            elif report.dark:
                self._schedule_retune(
                    f"dark view (median {report.median_luma:.0f}, longest warning streak {streak})"
                )
            else:
                self._schedule_retune("in-band view — clearing a stale hold")

    def _schedule_retune(self, reason: str) -> None:
        """Schedule at most one background exposure check.

        Wait briefly for the gesture to release the rig lock. Skip the check if
        the rig is still busy or another adjustment has superseded this one.
        """
        with self._pending_lock:
            if self._retune_pending is not None:
                return
            job = self._retune_pending = object()
        log.info("exposure re-tune scheduled: %s", reason)
        token = self._last_tune
        started = False

        def tune_if_current() -> None:
            # The early check below avoids taking the lock for stale work;
            # this check also covers an inline tune racing lock acquisition.
            if self._last_tune is token:
                self.tune_now()

        def run() -> None:
            nonlocal started
            with self._pending_lock:
                if self._retune_pending is not job:
                    return
                started = True
            try:
                time.sleep(self.RETUNE_DELAY_SECONDS)
                if self._last_tune is not token:
                    log.info("exposure re-tune superseded — skipped")
                    return
                self._with_rig_parked("exposure re-tune", tune_if_current)
            finally:
                with self._pending_lock:
                    if self._retune_pending is job:
                        self._retune_pending = None

        try:
            threading.Thread(target=run, name="exposure re-tune", daemon=True).start()
        except BaseException:
            # start() may launch the thread before raising (e.g. Ctrl-C).
            # Cancel only a job whose body has not entered; a running job
            # retains its reservation until its own finally block.
            with self._pending_lock:
                if not started and self._retune_pending is job:
                    self._retune_pending = None
            raise
