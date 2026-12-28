"""Manage one rig's devices, calibration and hardware lock.

Setup uses the rig directly to connect and calibrate devices. During normal
operation, the gesture API uses it to position the stylus and park it
between actions.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, NamedTuple

from physiclaw.common import paths
from physiclaw.common.logger.evidence import OperationRecorder
from physiclaw.common.text import read_json_object
from physiclaw.core.bridge import BridgeState
from physiclaw.core.calibration import PARK_PCT, Calibration, ScreenTransforms
from physiclaw.core.hardware.arm import StylusArm
from physiclaw.core.hardware.camera import NATIVE_CAMERA, Camera, CameraBackend
from physiclaw.core.hardware.grbl import NATIVE_SERIAL, SerialBackend
from physiclaw.core.hardware.iphone import SCREENSHOT_TIMEOUT_SECONDS, AssistiveTouch

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)

# Guarded actions skip this wait because their target can expire.
TOOL_LOCK_WAIT_SECONDS = 10.0


class RigBusyError(RuntimeError):
    """Another operation holds the hardware lock."""


class ArmParkError(RuntimeError):
    """An operation returned a result but the arm failed to park."""

    def __init__(self, *, receipt: str | None = None) -> None:
        message = "The action ran but the arm could not park."
        if receipt:
            message = f"{receipt}\nThe arm could not park."
        super().__init__(f"{message} Check its position before continuing.")


class RigRevision(NamedTuple):
    """Last completed mutating operation, timed on the same clock as camera frames."""

    number: int
    finished_at: float

    @property
    def next_number(self) -> int:
        """Revision published when the next mutating operation releases the lock."""
        return self.number + 1


def _layout_learned() -> bool:
    """Read the layout progress marker without importing the agent package."""
    data = read_json_object(paths.screen_layout_json())
    return data is not None and data.get("layout_learned") is True


class HardwareRig:
    """Own the device handles, calibration and lock for one phone rig.

    Construction leaves the devices disconnected. Hardware setup and saved
    calibration startup use this rig to connect and configure them.
    """

    def __init__(
        self,
        *,
        serial_backend: SerialBackend = NATIVE_SERIAL,
        camera_backend: CameraBackend = NATIVE_CAMERA,
    ) -> None:
        self._serial_backend = serial_backend
        self._camera_backend = camera_backend
        self._arm: StylusArm | None = None
        self._cam: Camera | None = None
        self.calibration: Calibration = Calibration()
        self._lock = threading.Lock()
        self._revision = RigRevision(0, 0.0)
        self._mutating = False
        self._lock_owner: int | None = None  # thread ident; see assert_locked
        self._lifecycle_lock = threading.Lock()  # device publication vs shutdown
        self._closed = False
        self._assistive_touch = AssistiveTouch()
        self._bridge: BridgeState | None = None
        self._ready = False
        self._park_failed = False
        # Does the GRBL work frame match `calibration`'s affine? See park().
        self._origin_pinned = False
        self.setup_recording: OperationRecorder | None = None

    # ─── Wiring ──────────────────────────────────────────────

    def attach_bridge(self, bridge: BridgeState) -> None:
        """Attach the bridge used for screenshot uploads and clipboard transfers."""
        self._bridge = bridge

    # ─── Ready state ──────────────────────────────────────────

    @property
    def ready(self) -> bool:
        """True only after setup has fully completed AND hardware is still up."""
        return self._ready and not self._park_failed and self.setup_complete

    @property
    def setup_complete(self) -> bool:
        """Whether final camera settling can run and publish readiness."""
        return (
            self.hardware_ready and self._origin_pinned and self._assistive_touch_ready
        )

    @property
    def _assistive_touch_ready(self) -> bool:
        return self._assistive_touch.ready and self.calibration.assistive_touch_verified

    def mark_ready(self) -> None:
        """Mark the rig ready after the caller has completed the readiness checks."""
        with self._lifecycle_lock:
            self._ready = not self._closed

    def unmark_ready(self) -> None:
        """Clear the ready flag until the rig can be checked again."""
        self._ready = False

    # ─── State queries ────────────────────────────────────────

    @property
    def hardware_ready(self) -> bool:
        """True when both devices are connected and their mappings passed validation."""
        return (
            not self._closed
            and self._arm is not None
            and self._cam is not None
            and self.calibration.transforms_ready
            and self.calibration.validated
        )

    def status(self) -> dict[str, object]:
        """Return current hardware and calibration state."""
        steps = self.calibration.summary()
        arm = self._arm
        if arm is not None and arm.MOVE_DIRECTIONS:
            steps["alignment"] = "OK"
        at_pos = self._assistive_touch.at_screen
        if self._assistive_touch_ready and at_pos is not None:
            sx, sy = at_pos
            steps["assistive_touch"] = f"({sx:.3f}, {sy:.3f})"
        return {
            "arm": self._arm is not None,
            "camera": self._cam is not None,
            "bridge": (self._bridge.connected if self._bridge is not None else False),
            "steps": steps,
            "calibrated": self.hardware_ready and self._origin_pinned,
            "ready": self.ready,
            "origin_pinned": self._origin_pinned,
            "layout_learned": _layout_learned(),
        }

    def require_hardware(self) -> None:
        """Require connected devices, validated mappings and a known arm origin.

        Setup uses the home gesture before it marks the rig ready.
        """
        if not self.hardware_ready:
            raise RuntimeError(
                "Hardware not set up. Run /setup to connect and calibrate."
            )
        # A loaded affine with an un-pinned frame (a mid-session arm
        # reconnect that never re-pinned) would land every gesture off by
        # the park vector — fail loudly instead of tapping a stale frame.
        if self.calibration.pct_to_grbl is not None and not self._origin_pinned:
            raise RuntimeError(
                "Arm work frame is not pinned to the calibration — restart "
                "the server (--hot-start with the arm at its park spot), or "
                "recalibrate."
            )

    # ─── Concurrency ──────────────────────────────────────────

    @property
    def busy(self) -> bool:
        """True during a mutating operation. Read-only lock holders leave this false."""
        return self._mutating

    @property
    def revision(self) -> RigRevision:
        """Read without blocking. Recheck under the lock before using a target."""
        return self._revision

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Hardware rig has shut down")

    def acquire(self, wait_seconds: float = 0, *, read_only: bool = False) -> None:
        """Acquire the hardware lock within the requested wait or raise RigBusyError."""
        self._require_open()
        if not self._lock.acquire(timeout=wait_seconds):
            raise RigBusyError(
                "PhysiClaw is busy — wait for the current operation to finish, then retry."
            )
        self._lock_owner = threading.get_ident()
        try:
            self._require_open()
        except BaseException:
            self.release()
            raise
        self._mutating = not read_only

    def release(self) -> None:
        """Publish any new revision before releasing the hardware lock."""
        # Even a failed operation may have moved the arm or changed calibration.
        if self._mutating:
            self._revision = RigRevision(self._revision.next_number, time.time())
            self._mutating = False
        self._lock_owner = None
        self._lock.release()

    def _held_by_this_thread(self) -> bool:
        """Return whether the calling thread owns the hardware lock."""
        return self._lock_owner == threading.get_ident()

    def assert_locked(self) -> None:
        """Raise RuntimeError if the calling thread does not own the hardware lock."""
        if not self._held_by_this_thread():
            raise RuntimeError(
                "hardware lock not held by this thread — wrap the call in "
                "rig.locked() or acquire()"
            )

    @contextmanager
    def try_locked(self, timeout: float) -> Iterator[bool]:
        """Yield whether the caller owns the lock within the timeout.

        Teardown can still close devices when the wait expires or is interrupted.
        A caller that already owns the lock keeps it on exit.
        """
        if self._held_by_this_thread():
            yield True
            return
        try:
            got = self._lock.acquire(timeout=timeout)
        except KeyboardInterrupt:
            # A second Ctrl-C during the bounded wait means "stop waiting",
            # not "abandon teardown" — this bracket exists for callers that
            # must proceed either way.
            got = False
        if got:
            self._lock_owner = threading.get_ident()
            self._mutating = True
        try:
            yield got
        finally:
            if got:
                self.release()

    @contextmanager
    def locked(
        self,
        wait_seconds: float = 0,
        *,
        check: Callable[[], None] | None = None,
        read_only: bool = False,
    ) -> Iterator[None]:
        """Hold the hardware lock for the block and release it on exit.

        The caller decides when to park. Read-only operations and failed
        precondition checks leave the revision unchanged.
        """
        self.acquire(wait_seconds, read_only=True)
        try:
            if check is not None:
                check()
            self._mutating = not read_only
            yield
        finally:
            self.release()

    @contextmanager
    def engaged(
        self,
        wait_seconds: float = 0,
        *,
        check: Callable[[], None] | None = None,
        require_park: bool = False,
    ) -> Iterator[None]:
        """Hold the lock for an operation that needs calibrated hardware.

        Recheck the devices and any caller precondition under the lock, before
        moving the stylus (even for parking). Attempt to park before
        releasing it, including when the operation raises. A failed final park
        blocks further actions. With require_park, it also fails the current
        call unless the operation already raised its own error.
        """

        def admit() -> None:
            if check is not None:
                check()
            self.require_hardware()
            if self._park_failed:
                raise RuntimeError(
                    "The previous operation could not park the arm. "
                    "Check its position and complete hardware setup before continuing."
                )

        self.require_hardware()
        with self.locked(wait_seconds=wait_seconds, check=admit):
            completed = False
            try:
                yield
                completed = True
            finally:
                try:
                    self.park()
                except Exception as exc:
                    self._park_failed = True
                    self.unmark_ready()
                    log.exception(
                        "engaged(): auto-park failed",
                        extra={
                            "console_message": "Arm could not park — check its position before continuing"
                        },
                    )
                    if require_park and completed:
                        raise ArmParkError() from exc

    # ─── Hardware connection ──────────────────────────────────

    def connect_arm(self) -> None:
        """Detect and connect the GRBL arm, closing any previous connection first.

        Apply the screen direction mapping if calibration supplies one. Reconnecting
        resets the work origin. Restore it from the park position or recalibrate
        before using absolute screen coordinates.
        """
        with self._lifecycle_lock:
            self._require_open()
            self.unmark_ready()
            self._origin_pinned = False
            old, self._arm = self._arm, None
        if old is not None:
            old.close()
        arm = StylusArm(backend=self._serial_backend)
        try:
            self._require_open()
            firmware = arm.setup()
            self._apply_bundle_to_arm(arm)
            # Shutdown can time out on the hardware lock while USB setup is
            # blocked. Publish only if it has not started; otherwise close
            # the late handle through the same failure cleanup below.
            with self._lifecycle_lock:
                self._require_open()
                self._arm = arm
        except BaseException:
            # An interrupted setup may leave the controller only partly configured.
            # Close the port before any caller can use that arm.
            try:
                arm.close()
            except Exception:
                log.exception("connect_arm: close after failed setup also failed")
            raise
        log.info(
            "Arm attached to rig — %s",
            firmware,
            extra={
                "event": "hardware.connected",
                "device_id": "arm",
                "console": True,
                "console_message": f"Arm ready — {firmware}",
            },
        )

    def connect_camera(self, index: int) -> None:
        """Replace the current camera with the device at the supplied index.

        Apply the calibrated rotation if available. A saved lens position is
        passed to the camera driver for restoration when the device opens.
        """
        self._require_open()
        self.disconnect_camera()
        cam = Camera(
            index, focus_value=self.calibration.cam_focus, backend=self._camera_backend
        )
        try:
            if self.calibration.cam_rotation is not None:
                cam.rotation = self.calibration.cam_rotation
            with self._lifecycle_lock:
                self._require_open()
                self._cam = cam
        except BaseException:
            try:
                cam.close()
            except Exception:
                log.exception("connect_camera: close after failed setup also failed")
            raise
        log.info(
            "Camera %s attached to rig",
            index,
            extra={
                "event": "hardware.connected",
                "device_id": str(index),
                "console": True,
                "console_message": "Camera ready",
            },
        )

    def disconnect_camera(self) -> bool:
        """Release the camera and clear readiness. Return whether a camera was closed.

        Setup uses this when an external camera preview needs exclusive access.
        """
        # Clear readiness and detach first: close() can fail after it has
        # already stopped the reader. That handle must not remain live.
        with self._lifecycle_lock:
            self.unmark_ready()
            cam, self._cam = self._cam, None
        if cam is None:
            return False
        cam.close()
        log.info("Camera disconnected", extra={"console": True})
        return True

    def restore_park_origin(self) -> bool:
        """Restore the arm's work coordinates assuming the stylus is parked.

        Reconnecting sets the current position to (0, 0). Assigning it the
        calibrated park coordinates restores the mapping without moving the arm.
        Return False if the arm or mapping is missing. The caller must establish
        that the stylus is physically at the park position.
        """
        if self._arm is None:
            return False
        park_xy = self.calibration.pct_to_grbl_mm(*PARK_PCT)
        if park_xy is None:
            return False
        self._arm.set_work_position(*park_xy)
        self._origin_pinned = True  # frame and affine agree again
        log.info("Re-pinned GRBL origin from park spot %s", PARK_PCT)
        return True

    @property
    def origin_pinned(self) -> bool:
        """Whether the GRBL work frame matches `calibration`'s affine."""
        return self._origin_pinned

    def install_arm_calibration(self, pct_to_grbl: np.ndarray) -> None:
        """Install a measured arm mapping, update movement directions and mark the origin known."""
        self._replace_arm_mapping(pct_to_grbl)
        self._apply_bundle_to_arm()
        self._origin_pinned = True

    def borrow_arm_calibration(self, pct_to_grbl: np.ndarray) -> None:
        """Use a saved arm mapping to start calibration from park.

        The caller still needs to restore the origin at park and remove this
        provisional mapping if the probe fails.
        """
        self._replace_arm_mapping(pct_to_grbl)

    def uninstall_arm_calibration(self) -> None:
        """Clear the mapping and its origin. Park first if the current mapping is still needed."""
        self._replace_arm_mapping(None)

    def _replace_arm_mapping(self, pct_to_grbl: np.ndarray | None) -> None:
        """Changing the arm mapping invalidates its pin and both end-to-end checks."""
        self.calibration.pct_to_grbl = pct_to_grbl
        self.calibration.validated = False
        self.calibration.assistive_touch_verified = False
        self._origin_pinned = False
        self.unmark_ready()

    def _apply_bundle_to_arm(self, arm: StylusArm | None = None) -> None:
        """Propagate cached calibration into the newly-connected arm."""
        arm = self._arm if arm is None else arm
        if arm is None:
            return
        cal = self.calibration
        if cal.pct_to_grbl is not None:
            p = cal.pct_to_grbl
            right_vec = (float(p[0, 0]), float(p[1, 0]))
            down_vec = (float(p[0, 1]), float(p[1, 1]))
            arm.set_direction_mapping(right_vec, down_vec)

    # ─── Hardware accessors ───────────────────────────────────

    @property
    def arm(self) -> StylusArm | None:
        """The connected arm, or None before connection."""
        return self._arm

    @property
    def cam(self) -> Camera | None:
        """The connected camera, or None. See ``require_cam()``."""
        return self._cam

    @property
    def bridge(self) -> BridgeState | None:
        """The attached server-side bridge, or None before assembly."""
        return self._bridge

    def require_bridge(self) -> BridgeState:
        """Return the attached phone bridge or raise RuntimeError."""
        if self._bridge is None:
            raise RuntimeError("Bridge not attached — server assembly incomplete")
        return self._bridge

    def require_arm(self) -> StylusArm:
        """Return the connected arm or raise RuntimeError."""
        if self._arm is None:
            raise RuntimeError("Arm not connected. Run /setup to connect it.")
        return self._arm

    def require_cam(self) -> Camera:
        """Return the connected camera or raise RuntimeError."""
        if self._cam is None:
            raise RuntimeError("Camera not connected. Run /setup to connect it.")
        return self._cam

    @property
    def transforms(self) -> ScreenTransforms | None:
        return self.calibration.transforms()

    def require_transforms(self) -> ScreenTransforms:
        """Return the calibrated coordinate transforms or raise RuntimeError."""
        t = self.calibration.transforms()
        if t is None:
            raise RuntimeError("Screen calibration not done")
        return t

    @property
    def assistive_touch(self) -> AssistiveTouch:
        return self._assistive_touch

    def require_assistive_touch(self) -> AssistiveTouch:
        """Return the verified AssistiveTouch setup or raise RuntimeError."""
        if not self._assistive_touch_ready:
            raise RuntimeError("AssistiveTouch not calibrated — run /setup first")
        return self._assistive_touch

    # ─── AssistiveTouch operations ────────────────────────────
    # AT gestures are rig plumbing, not agent gestures: AssistiveTouch
    # needs the arm, bridge, and transforms — all rig-owned — so the
    # wiring lives here and callers never unpack it. Caller must hold
    # the hardware lock.

    def take_screenshot(
        self, timeout: float = SCREENSHOT_TIMEOUT_SECONDS
    ) -> bytes | None:
        """Trigger the iOS capture-and-upload Shortcut via AssistiveTouch;
        return the uploaded image bytes, or None on upload timeout."""
        self.assert_locked()
        at = self.require_assistive_touch()
        return at.take_screenshot(
            self.require_arm(),
            self.require_bridge(),
            self.require_transforms().pct_to_grbl,
            timeout=timeout,
        )

    def at_long_press(self) -> None:
        """Long-press the AssistiveTouch button (fires the clipboard Shortcut)."""
        self.assert_locked()
        at = self.require_assistive_touch()
        at.long_press(self.require_arm(), self.require_transforms().pct_to_grbl)

    def sync_clipboard(self, text: str, timeout: float) -> bool:
        """Queue text, long-press AssistiveTouch and wait for bridge confirmation.

        The caller holds the rig lock. At timeout, the bridge checks for a late
        confirmation and clears unconfirmed text under the same lock used for
        fetches. A false result means a later shortcut cannot fetch that text.
        """
        self.assert_locked()
        bridge = self.require_bridge()
        bridge.send_text(text)
        try:
            self.at_long_press()
            if bridge.wait_clipboard(timeout=timeout):
                return True
            return bridge.expire_text()
        except BaseException:
            # Retire queued text on either a failed gesture or an interrupted
            # wait, so a later Shortcut cannot fetch a cancelled operation.
            bridge.clear_text()
            raise

    # ─── Primitive movements ─────────────────────────────────

    def recover_park(self) -> None:
        """Retry a failed park before setup's Home gesture, which precedes readiness."""
        if self._park_failed:
            with self.locked(wait_seconds=TOOL_LOCK_WAIT_SECONDS):
                self.require_hardware()
                self.park()

    def park(self) -> None:
        """Move the stylus to its off-screen rest position. The caller holds the rig lock.

        Skip movement if the arm, its mapping or its calibrated origin is missing.
        After a reconnect, the controller's coordinates may no longer identify
        the physical park position.
        """
        if self._arm is None:
            return
        park_xy = self.calibration.pct_to_grbl_mm(*PARK_PCT)
        if park_xy is None:
            return
        if not self._origin_pinned:
            log.warning(
                "park skipped: work frame not pinned to the affine",
                extra={
                    "console_message": "Arm parking skipped — calibrate its position in hardware setup"
                },
            )
            return
        self._arm.rapid_to(*park_xy)
        self._arm.wait_idle()
        self._park_failed = False

    def move_to_bbox_center(self, bbox: Sequence[float]) -> None:
        """Move arm to the center of a bbox [left, top, right, bottom] (0-1).
        Caller must hold the hardware lock."""
        self.assert_locked()
        t = self.require_transforms()
        cx, cy = t.bbox_center_pct(bbox)
        gx, gy = t.pct_to_grbl_mm(cx, cy)
        arm = self.require_arm()
        arm.rapid_to(gx, gy)
        arm.wait_idle()

    def swipe_from_bbox(
        self,
        bbox: Sequence[float],
        direction: str,
        dist: float,
        speed: str,
        start_dwell: float = 0.0,
        end_dwell: float = 0.0,
    ) -> None:
        """Swipe from the box center by a fraction of screen width or height.

        The caller holds the hardware lock. The two dwell times are in seconds
        and keep the tip down at the start and end of the stroke.
        """
        self.assert_locked()
        t = self.require_transforms()
        ex, ey = t.swipe_end_pct(bbox, direction, dist)
        ex_mm, ey_mm = t.pct_to_grbl_mm(ex, ey)
        self.move_to_bbox_center(bbox)
        self.require_arm().swipe_to(
            ex_mm, ey_mm, speed, start_dwell=start_dwell, end_dwell=end_dwell
        )

    # ─── Lifecycle ─────────────────────────────────────────────

    def _park_for_teardown(self) -> None:
        """Park using the calibrated mapping if available.

        Without an arm mapping, return to the controller's work origin. The
        controller cannot detect a gantry that was moved by hand.
        """
        if self._arm is None:
            return
        if self.calibration.pct_to_grbl is not None:
            self.park()
        else:
            self._arm.return_to_origin()

    def shutdown(self, lock_timeout: float = 5.0) -> None:
        """Close the rig and prevent new device connections. Repeated calls do nothing.

        Wait up to ``lock_timeout`` seconds for exclusive access. With the lock,
        lift the stylus before parking. If the lift fails or the lock is busy,
        skip the move. In all cases, attempt to close both device handles.
        """

        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            self.unmark_ready()

        def _safe(action: Callable[[], object], desc: str) -> bool:
            try:
                action()
                return True
            except BaseException:
                # Teardown must finish even if another Ctrl-C interrupts a
                # device call; the terminal flag prevents a later retry.
                log.exception("shutdown: %s failed", desc)
                return False

        # Allow an in-flight operation to finish, but bound the wait during shutdown.
        with self.try_locked(lock_timeout) as got:
            if got:
                arm = self._arm
                if arm is not None and _safe(arm.lift_stylus, "lift stylus"):
                    log.debug(
                        "Parking the arm",
                        extra={"event": "hardware.parking"},
                    )
                    _safe(self._park_for_teardown, "park")

            # Transfer ownership once, even on timeout: a current lock
            # holder may be disconnecting a device while shutdown runs.
            with self._lifecycle_lock:
                arm, self._arm = self._arm, None
                cam, self._cam = self._cam, None
                self._origin_pinned = False

            if not got and arm is not None:
                # The other thread may still be moving the arm. Closing must not start another move.
                log.warning(
                    "shutdown: hardware lock still held; closing without parking"
                )
            if arm is not None:
                _safe(arm.close, "arm close")
            if cam is not None:
                _safe(cam.close, "camera close")
