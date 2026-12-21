"""Phone actions for Python callers and MCP tools.

``_observed`` holds the rig lock while the observer captures the screen
before and after an action. Individual gestures, batched steps and iOS
navigation gestures share the ``_execute`` dispatcher.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, assert_never

from physiclaw.common.bbox import Bbox, validate_bbox
from physiclaw.common.gesture_vocab import STEP_ARG, STEP_TOOL
from physiclaw.common.listing import KINDS, ElementKind
from physiclaw.core.orchestration import gestures, unlock
from physiclaw.core.orchestration.clipboard import (
    ClipboardSyncError,
    ClipboardSyncState,
)
from physiclaw.core.orchestration.observation import (
    GestureObserver,
    GestureResult,
    ViewResult,
)
from physiclaw.core.orchestration.perception import Perception
from physiclaw.core.orchestration.rig import TOOL_LOCK_WAIT_SECONDS, HardwareRig
from physiclaw.core.vision.util import decode_image

log = logging.getLogger(__name__)


class PhysiClaw:
    """Read the phone screen and perform gestures on a calibrated rig.

    Target boxes use [left, top, right, bottom] coordinates from 0 to 1.
    """

    def __init__(self, *, rig: HardwareRig | None = None) -> None:
        self.rig = HardwareRig() if rig is None else rig
        self.perception = Perception(self.rig)
        self.enabled_detectors: tuple[ElementKind, ...] = KINDS
        # Resolve the current mappings on each gesture so recalibration takes effect.
        self._validator = gestures.GestureValidator(
            assistive_touch=lambda: self.rig.assistive_touch,
            transforms=lambda: self.rig.require_transforms(),
        )
        self._clipboard = ClipboardSyncState()
        self._unlock = unlock.PhoneUnlock()
        # Look up perception callbacks at capture time so replacements take effect.
        self._observer = GestureObserver(
            park=self.rig.park,
            grab=lambda: self.perception.cropped_snapshot(),
            detect=lambda frame, kinds: self.perception.detect(frame, kinds),
            on_quality=lambda report, streak: self.perception.on_quality_report(
                report, streak
            ),
            fix_exposure=lambda: self.perception.tune_now(),
            needs_fix=lambda report: self.perception.needs_inline_fix(report),
        )

    # ─── Lifecycle ─────────────────────────────────────────────

    def become_ready(self) -> bool:
        """Return whether the rig is ready for use.

        If setup is complete, park the arm and attempt to tune exposure under
        the same lock. A parking error prevents readiness. A tuning error is
        logged and readiness can still proceed. An already-ready rig skips both
        operations.
        """
        if self.rig.ready:
            return True
        try:
            with self.rig.locked(wait_seconds=TOOL_LOCK_WAIT_SECONDS):
                if self.rig.ready:
                    return True
                # A reconnect invalidates the arm's work frame. Settling the
                # camera cannot make gestures safe until it has been re-pinned.
                if not self.rig.setup_complete:
                    return False
                try:
                    self.rig.park()
                except Exception:
                    log.exception(
                        "Arm could not park before readiness",
                        extra={
                            "console_message": "Arm could not park — check its position before continuing"
                        },
                    )
                    return False
                try:
                    self.perception.tune_now()
                except Exception:
                    log.exception(
                        "camera settle failed — continuing readiness",
                        extra={
                            "console_message": "Camera adjustment failed — continuing with current settings"
                        },
                    )
                self.rig.mark_ready()
                return self.rig.ready
        except RuntimeError as exc:
            log.info("ready setup skipped: %s", exc)
            return False

    def shutdown(self) -> None:
        """Shut down the rig, releasing the stylus and parking it when possible."""
        self.rig.shutdown()

    # ─── Screen views ─────────────────────────────────────────

    def peek(self) -> ViewResult:
        """Return a rectified camera view, an element listing and any quality warning.

        The observer retries once when focus is unconfirmed or the frame is
        overexposed. It may then adjust exposure. The timestamp is the host
        publication time of the selected frame.
        """
        with self.rig.engaged(wait_seconds=TOOL_LOCK_WAIT_SECONDS):
            grab = self._observer.peek_frame()
            assert grab.frame is not None and grab.report is not None
            jpeg, listing = self._observer.render_view(
                grab.frame, detect=self.enabled_detectors
            )
            warning = self._observer.observe_quality(
                "peek", grab.report, retuned=grab.retuned
            )
            return ViewResult(
                jpeg=jpeg,
                listing=listing,
                observed_after=grab.observed_after,
                warning=warning,
                detect=self.enabled_detectors,
            )

    def screenshot(self) -> tuple[bytes, str]:
        """Return a JPEG and element listing from the phone's screenshot.

        Raise TimeoutError if the phone shortcut does not upload an image.
        """
        with self.rig.engaged(wait_seconds=TOOL_LOCK_WAIT_SECONDS):
            data = self.rig.take_screenshot()
            if data is None:
                hint = self.rig.require_bridge().connectivity_hint()
                raise TimeoutError(
                    f"Screenshot upload timed out — {hint or 'check the iOS Shortcut'}"
                )

            frame = decode_image(data)
            # Detect at the original resolution before resizing the JPEG for the agent.
            return self._observer.render_view(frame, detect=self.enabled_detectors)

    # ─── Gesture primitives ────────────────────────────────────

    def _press(
        self, bbox: Sequence[float], gesture: Literal["tap", "double_tap", "long_press"]
    ) -> None:
        """Press the target center after checking it clears the AssistiveTouch button."""
        self._validator.require_no_at_overlap(bbox, gesture)
        self.rig.move_to_bbox_center(bbox)
        arm = self.rig.require_arm()
        getattr(arm, gesture)()
        arm.wait_idle()

    def _swipe(self, step: gestures.Swipe) -> None:
        """Swipe from the target center after checking the path for AssistiveTouch."""
        self._validator.require_no_at_crossing(step.bbox, step.direction, step.size)
        self.rig.swipe_from_bbox(
            step.bbox,
            step.direction,
            gestures.SWIPE_DISTANCES[step.size],
            step.speed,
            start_dwell=step.start_dwell,
            end_dwell=step.end_dwell,
        )

    def _observed(
        self, act: Callable[[], str], *, include_detections: bool = True
    ) -> GestureResult:
        """Hold the rig lock across both screen captures and the action."""
        with self.rig.engaged(wait_seconds=TOOL_LOCK_WAIT_SECONDS):
            return self._observer.with_view(
                act, detect=self.enabled_detectors if include_detections else ()
            )

    def _execute(self, step: gestures.Gesture) -> str:
        """Execute one validated gesture while the caller holds the rig lock."""
        self.rig.assert_locked()
        match step:
            case gestures.Tap(bbox):
                self._press(bbox, "tap")
                return f"Tapped at bbox {bbox}"
            case gestures.DoubleTap(bbox):
                self._press(bbox, "double_tap")
                return f"Double tapped at bbox {bbox}"
            case gestures.LongPress(bbox):
                self._press(bbox, "long_press")
                return f"Long pressed at bbox {bbox}"
            case gestures.Swipe():
                self._swipe(step)
                return f"Swiped {step.direction} {step.size} at bbox {step.bbox}"
            case gestures.SendToClipboard(text):
                return self._send_to_clipboard(text)
            case _:
                assert_never(step)

    def _run_gesture(self, step: gestures.Gesture) -> GestureResult:
        """Run one gesture and return its outcome and final view."""
        return self._observed(lambda: self._execute(step))

    def _run_macro(
        self,
        steps: tuple[gestures.Gesture, ...],
        result: str,
        *,
        include_detections: bool = True,
    ) -> GestureResult:
        """Run the steps under one rig lock and observe the result of the whole sequence."""

        def act() -> str:
            for step in steps:
                self._execute(step)
            return result

        return self._observed(act, include_detections=include_detections)

    # ─── Public gestures (with lock) ─────────────────────────

    def tap(self, bbox: list[float] | Bbox) -> GestureResult:
        """Single tap at the center of a bbox."""
        return self._run_gesture(gestures.Tap(validate_bbox(bbox)))

    def double_tap(self, bbox: list[float] | Bbox) -> GestureResult:
        """Double tap at the center of a bbox."""
        return self._run_gesture(gestures.DoubleTap(validate_bbox(bbox)))

    def long_press(self, bbox: list[float] | Bbox) -> GestureResult:
        """Press and hold at the center of the target box."""
        return self._run_gesture(gestures.LongPress(validate_bbox(bbox)))

    def swipe(
        self,
        bbox: list[float] | Bbox,
        direction: gestures.Direction,
        size: gestures.Size = "m",
        speed: gestures.Speed = "medium",
    ) -> GestureResult:
        """Swipe from the box center, stopping at the screen edge if necessary.

        Direction is up, down, left or right. Sizes s, m, l, xl and xxl
        specify increasing fractions of screen height for vertical swipes
        and screen width for horizontal swipes. Speed is slow, medium or fast.
        """
        self._validator.validate_swipe(bbox, direction, size, speed)
        return self._run_gesture(gestures.Swipe(bbox, direction, size, speed))

    def _send_to_clipboard(self, text: str) -> str:
        """Copy text while the caller holds the rig lock.

        Raise on timeout so a sequence stops before pasting stale text. Report
        only the character count because clipboard text can contain strings
        that the verdict parser would interpret as an action result.
        """
        # Check setup first so a later shortcut cannot fetch text from a failed call.
        self.rig.require_assistive_touch()
        timeout = self._clipboard.begin()
        if self.rig.sync_clipboard(text, timeout):
            self._clipboard.confirm()
            return f"Copied {len(text)} chars to phone clipboard"
        raise ClipboardSyncError(
            self._clipboard.record_miss(self.rig.require_bridge().connectivity_hint())
        )

    def send_to_clipboard(self, text: str) -> str:
        """Copy text via AssistiveTouch and return a confirmation without a view.

        Raise ``ClipboardSyncError`` if the bridge receives no delivery confirmation.
        """
        with self.rig.engaged(wait_seconds=TOOL_LOCK_WAIT_SECONDS):
            return self._send_to_clipboard(text)

    def _run_step(self, tool: object, arg: object) -> str:
        """Validate one sequence step immediately before executing it under the lock."""
        return self._execute(self._validator.parse_step(tool, arg))

    def sequence(self, steps: Sequence[Mapping[str, object]]) -> GestureResult:
        """Run steps under one rig lock and return the final view when available.

        Each step is validated just before it runs. If a step fails,
        the result text identifies it and the sequence stops. Earlier actions
        remain in effect. Use separate calls if you need an intermediate view
        to choose the next target.
        """

        def act() -> str:
            lines = []
            for i, step in enumerate(steps, 1):
                # Keep malformed steps inside the try so prior results survive.
                # The failure parser requires a single-token tool label.
                label = "?"
                try:
                    tool = step[STEP_TOOL]
                    if isinstance(tool, str) and tool.isidentifier():
                        label = tool
                    result = self._run_step(tool, step.get(STEP_ARG))
                    lines.append(f"{i} {label} ok — {result}")
                except Exception as e:
                    lines.append(f"{i} {label} FAIL ({e})")
                    break
            return "\n".join(lines)

        return self._observed(act)

    # ─── Macro gestures (iOS recipes in gestures.py) ─────────

    def home_screen(self) -> GestureResult:
        """Go to the home screen via bottom-edge swipe up."""
        return self._run_macro(gestures.HOME_SCREEN, "Went to home screen")

    def return_home_for_setup(self) -> None:
        """Perform the home gesture during setup without running element detection."""
        self._run_macro(
            gestures.HOME_SCREEN, "Went to home screen", include_detections=False
        )

    def go_back(self) -> GestureResult:
        """Swipe right from the left edge and return the resulting view."""
        return self._run_macro(gestures.GO_BACK, "Swiped right from the left edge")

    def force_quit(self) -> GestureResult:
        """Open the iOS app switcher, dismiss the current app and return the resulting view."""
        return self._run_macro(gestures.FORCE_QUIT, "Force-quit current app")

    def unlock_phone(self) -> GestureResult:
        """Try the test phone's 111111 passcode once. Requires OCR.

        Inspect the returned view to determine whether the phone unlocked.
        """
        if "text" not in self.enabled_detectors:
            raise RuntimeError(
                "unlock_phone requires OCR. Restart the server with --ocr."
            )
        return self._observed(
            lambda: self._unlock.unlock_phone(
                self._execute, self.perception, self.rig.park
            ),
        )
