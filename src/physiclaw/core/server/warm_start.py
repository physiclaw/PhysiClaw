"""Reconnect the rig using saved calibration.

Both startup modes assume the stylus is still at its off-screen park
position when restoring the arm's coordinate origin. Warm start checks
two targets with the camera and stylus. Hot start skips those checks, so
it cannot detect an arm or phone that moved while disconnected.
"""

import logging
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING

from physiclaw.common.config import CONFIG

# Preserve the public warm_start.wait_for_port import.
from physiclaw.core.server.net import wait_for_port as wait_for_port

if TYPE_CHECKING:
    from physiclaw.core.bridge import CalibrationState, PageState
    from physiclaw.core.calibration.state import Calibration
    from physiclaw.core.orchestration import HardwareRig, PhysiClaw

log = logging.getLogger(__name__)


def resume_flag(verify: bool) -> str:
    """Return the CLI flag for startup with or without tap verification."""
    return "--warm-start" if verify else "--hot-start"


# Maximum wait for the phone to poll the bridge.
BRIDGE_WAIT_TIMEOUT = CONFIG.warm_start.bridge_wait_timeout_seconds
# Require sustained polling before asking the phone to display tap targets.
BRIDGE_SETTLE_SECONDS = CONFIG.warm_start.bridge_settle_seconds


def _sanity(
    physiclaw: "PhysiClaw", calib: "CalibrationState", phone: "PageState"
) -> bool:
    """Return whether the camera located both targets and both taps landed within tolerance."""
    from physiclaw.core.calibration.calibrate import validate_calibration
    from physiclaw.core.calibration.validate import (
        WARM_START_TARGET_COUNT,
        summarize_validation,
    )

    rig = physiclaw.rig
    cal = rig.calibration
    pct_to_grbl, pct_to_cam, cam_size = cal.pct_to_grbl, cal.pct_to_cam, cal.cam_size
    if pct_to_grbl is None or pct_to_cam is None or cam_size is None:
        raise RuntimeError("_sanity called without a complete calibration bundle")
    num_tests = WARM_START_TARGET_COUNT
    phone.set_mode("calibrate")
    try:
        results = validate_calibration(
            rig.require_arm(),
            rig.require_cam(),
            calib,
            cal.effective_rotation(),
            pct_to_grbl,
            pct_to_cam,
            cam_size=cam_size,
            num_tests=num_tests,
        )
    finally:
        phone.set_mode("bridge")

    summary = summarize_validation(results, expected=num_tests)
    if summary.accepted:
        log.info(f"--warm-start: sanity passed ({summary.passed}/{num_tests} targets)")
        return True
    received = sum(1 for r in results if r.get("error", 999) < 999)
    if received == 0:
        log.error(
            "--warm-start: sanity — no taps registered. "
            "Is the phone's /bridge page open and foregrounded?"
        )
    elif any(r.get("camera_observed") is False for r in results):
        log.error(
            f"--warm-start: camera could not locate all calibration dots "
            f"({summary.passed}/{num_tests} targets passed, {received}/{num_tests} touches received). "
            "Check the bridge page, camera exposure and framing.",
            extra={
                "console": True,
                "console_message": "The camera could not locate all calibration dots. "
                "Check the bridge page, camera exposure and framing.",
            },
        )
    else:
        log.error(
            f"--warm-start: sanity — {summary.passed}/{num_tests} targets passed "
            f"({received}/{num_tests} touches received). Calibration looks stale "
            f"(arm, phone, or camera likely moved since last setup).",
            extra={
                "console_message": "Calibration check failed. "
                "Run `physiclaw setup hardware`."
            },
        )
    return False


def _load_resume_calibration(verify: bool) -> "Calibration | None":
    """Load a complete bundle with verified geometry and AssistiveTouch setup."""
    from physiclaw.core.calibration.state import BUNDLE_PATH, Calibration

    flag = resume_flag(verify)
    loaded = Calibration.load(BUNDLE_PATH)
    if loaded is None:
        if BUNDLE_PATH.exists():
            log.error(
                f"{flag}: calibration bundle on disk is unreadable or "
                "incompatible — run `physiclaw` to open the setup wizard "
                "or `physiclaw setup hardware` with a running server",
                extra={
                    "console_message": "Saved calibration is invalid. "
                    "Run `physiclaw` without startup flags to recalibrate."
                },
            )
        else:
            log.error(
                f"{flag}: no calibration bundle on disk",
                extra={
                    "console_message": "No saved calibration — run `physiclaw setup hardware`"
                },
            )
        return None
    log.info(
        f"{flag}: loaded bundle (rotation={loaded.cam_rotation}, "
        f"complete={loaded.complete})",
        extra={
            "event": "calibration.restoring",
            "console": True,
            "console_message": "Checking saved calibration"
            if verify
            else "Using saved calibration",
        },
    )
    if not loaded.complete:
        # Leave live setup geometry untouched if the saved bundle is incomplete.
        log.error(
            f"{flag}: bundle on disk is incomplete",
            extra={
                "console_message": "Saved calibration is incomplete — run `physiclaw setup hardware`"
            },
        )
        return None
    if not loaded.validated:
        log.error(
            "%s: saved calibration has not passed validation — run `physiclaw setup hardware`",
            flag,
        )
        return None
    if not loaded.assistive_touch_verified:
        log.error(
            "%s: saved AssistiveTouch setup is unverified — run `physiclaw setup hardware`",
            flag,
        )
        return None
    return loaded


def _phone_dimensions_match(
    saved: Mapping[str, object] | None, reported: Mapping[str, object] | None
) -> bool:
    """Return false if the saved and reported values differ for any shared dimension."""
    if saved is not None and reported is not None:
        for field in ("width", "height", "viewport_width", "viewport_height"):
            if field in saved and field in reported and reported[field] != saved[field]:
                log.error(
                    "Phone %s changed from %s to %s — remeasure the viewport in setup",
                    field,
                    saved[field],
                    reported[field],
                )
                return False
    return True


def _restore_phone_geometry(
    rig: "HardwareRig", saved: "Calibration", calib: "CalibrationState", flag: str
) -> bool:
    """Restore the viewport shift and AssistiveTouch target.

    Keep the phone's current dimensions when available. Reject a dimension
    mismatch or an invalid target before connecting hardware.
    """
    shift = saved.viewport_shift
    if shift is None:
        return False
    with calib.lock:
        if not _phone_dimensions_match(saved.screen_dimension, calib.screen_dimension):
            return False
        try:
            rig.assistive_touch.compute_at_screen_pos(shift)
        except ValueError as exc:
            log.error("%s: %s", flag, exc)
            return False
        if calib.screen_dimension is None:
            calib.screen_dimension = saved.screen_dimension
        calib.viewport_shift = shift
    return True


def _reconnect(
    rig: "HardwareRig", cam_index: int, saved: "Calibration", flag: str
) -> bool:
    """Connect the devices, check the camera aspect ratio and request origin restoration."""
    try:
        rig.connect_arm()
        rig.connect_camera(cam_index)
    except Exception as e:
        log.error(
            f"{flag}: hardware reconnect failed: {e}",
            exc_info=True,
            extra={
                "console_message": "Hardware could not reconnect — check arm and camera USB connections"
            },
        )
        return False

    cam = rig.cam
    if cam is None:
        raise RuntimeError(f"{flag}: camera missing after connect")
    live = cam.rotated_frame()
    if live is None:
        log.error(
            f"{flag}: camera produced no frame",
            extra={
                "console_message": "Camera returned no image — check USB and power, then restart PhysiClaw"
            },
        )
        return False
    live_h, live_w = live.shape[:2]
    if not saved.reconcile_cam_size((live_w, live_h)):
        log.error(
            f"{flag}: capture aspect ratio changed since calibration "
            "— run `physiclaw` setup again",
            extra={
                "console_message": "Camera framing changed — run `physiclaw setup hardware`"
            },
        )
        return False

    # Reconnecting reset the controller origin. Treat the current position as park.
    if not rig.restore_park_origin():
        log.error("%s: could not restore the arm origin — run hardware setup", flag)
        return False
    return True


def _verify_phone(
    physiclaw: "PhysiClaw",
    saved: "Calibration",
    calib: "CalibrationState",
    phone: "PageState",
) -> bool:
    """Wait for the bridge in interactive sessions, then test the saved mapping."""
    rig = physiclaw.rig
    if sys.stdin.isatty():
        log.info(
            "Open or refresh /bridge on the phone (foreground, unlocked) "
            "— waiting up to %ss for steady polling",
            BRIDGE_WAIT_TIMEOUT,
            extra={"event": "bridge.waiting", "console": True},
        )
        if not rig.require_bridge().wait_for_connection(
            BRIDGE_WAIT_TIMEOUT, BRIDGE_SETTLE_SECONDS
        ):
            log.error(
                "--warm-start: /bridge page not polling within "
                f"{BRIDGE_WAIT_TIMEOUT}s — open or refresh /bridge on the phone."
            )
            return False
    else:
        log.info("--warm-start: non-interactive; running sanity immediately")

    if not _phone_dimensions_match(saved.screen_dimension, calib.screen_dimension):
        return False
    saved.begin_validation()
    return _sanity(physiclaw, calib, phone)


def _park_after_resume(rig: "HardwareRig", flag: str) -> bool:
    """Attempt to park the arm and retire matching saved validation if parking raises.

    A true result means the park call returned normally. The rig skips motion
    when the arm is absent or its coordinate frame is unknown. An interrupt
    propagates after the validation cleanup.
    """
    parked = False
    try:
        rig.park()
        parked = True
    except Exception:
        log.exception(f"{flag}: auto-park after resume failed")
    finally:
        if not parked:
            rig.calibration.begin_validation()
    return parked


def try_resume(
    cam_index_override: int | None,
    *,
    verify: bool = True,
    physiclaw: "PhysiClaw",
    calib: "CalibrationState",
    phone: "PageState",
) -> bool:
    """Restore saved calibration and return whether the rig is ready.

    Warm start verifies the camera and arm against on-screen targets, then
    sends the phone home. Hot start skips the taps and home gesture. Both
    modes require the arm origin to be restored before proceeding.
    """
    flag = resume_flag(verify)
    rig = physiclaw.rig
    # Setup can invalidate the saved verification. Read it under the same
    # lock that protects installing the mappings and re-pinning the arm.
    with rig.locked():
        saved = _load_resume_calibration(verify)
        if saved is None:
            return False
        cam_index = (
            cam_index_override if cam_index_override is not None else saved.cam_index
        )
        if cam_index is None:
            cam_index = 0
        if not _restore_phone_geometry(rig, saved, calib, flag):
            return False

        # Install the mappings now, but withhold readiness until parking succeeds.
        saved.validated = False
        saved.assistive_touch_verified = False
        rig.calibration = saved
        try:
            if not _reconnect(rig, cam_index, saved, flag):
                return False
            if verify:
                if not _verify_phone(physiclaw, saved, calib, phone):
                    return False
            else:
                log.info(
                    f"{flag}: trusting the parked arm — skipping bridge wait, "
                    "target checks, and home-screen swipe"
                )
        finally:
            # Even a failed check can leave the stylus over the screen.
            # park() skips motion if reconnect never restored the origin.
            parked = _park_after_resume(rig, flag)
        if not parked:
            return False
        if not _phone_dimensions_match(saved.screen_dimension, calib.screen_dimension):
            return False
        saved.cam_index = cam_index
        if verify:
            # Publish the new verification only after the checks and parking succeed.
            saved.save_validated(assistive_touch_verified=True)
        else:
            saved.validated = True
            saved.assistive_touch_verified = True
    # Return home and settle the camera outside the lock. Each acquires it again.
    if verify:
        physiclaw.return_home_for_setup()
    if not physiclaw.become_ready():
        log.warning(f"{flag}: readiness was not confirmed; retry when hardware is idle")
        return False
    log.info(f"{flag}: resumed from bundle (cam={cam_index}) — MCP tools ready")
    return True
