"""Warm-start: resume from the saved Calibration bundle.

``try_resume`` (called only when ``physiclaw server --warm-start`` or
``--hot-start`` is passed) loads the bundle from disk into
``rig.calibration``, reconnects hardware, runs an end-to-end sanity tap,
and flips the ready flag only if every test passes. ``--hot-start``
(``verify=False``) is the same resume minus every step that touches the
phone: no bridge wait, no sanity tap, no home-screen swipe — the user
vouches that nothing moved. A plain ``physiclaw server`` boot ignores
the bundle entirely — see ``core/server/app.py``.

The resting-position invariant is what makes warm-start work at all. The
arm parks at the off-screen spot (``PARK_PCT``) between every operation
and on clean shutdown, so on reconnect the tip is sitting there — not at
the calibrated origin. ``arm.setup()``'s ``G92 X0 Y0`` would wrongly
declare the park spot to be ``(0, 0)`` and shift the whole frame, so
``restore_park_origin`` re-pins the origin from the park coordinate to
keep ``pct_to_grbl`` valid. The sanity tap is the only mechanism that
catches violations of this invariant (crash mid-move, power cut, arm
bumped — anything that leaves the tip somewhere other than the park
spot). Under ``--hot-start`` nothing catches them: the first symptom of
a violated invariant is a gesture landing off-target.
"""

import logging
import sys
from typing import TYPE_CHECKING, cast

from physiclaw.common.config import CONFIG

# Re-exported from core.server.net (its true home) so existing callers —
# `warm_start.wait_for_port`, `from ...warm_start import wait_for_port` —
# keep working. The redundant alias marks it an intentional re-export.
from physiclaw.core.server.net import wait_for_port as wait_for_port

if TYPE_CHECKING:
    from physiclaw.core.bridge import CalibrationState, PageState
    from physiclaw.core.calibration import ViewportShift
    from physiclaw.core.calibration.state import Calibration
    from physiclaw.core.orchestration import PhysiClaw

log = logging.getLogger(__name__)


def resume_flag(verify: bool) -> str:
    """User-facing CLI flag for a resume mode — the single source of the
    verify → ``--warm-start`` / ``--hot-start`` mapping, shared with
    ``cli/server.py``'s log messages."""
    return "--warm-start" if verify else "--hot-start"


# How long to wait for the phone to (re)load /bridge, in seconds.
BRIDGE_WAIT_TIMEOUT = CONFIG.warm_start.bridge_wait_timeout_seconds
# After a /bridge load is detected, let the page finish rendering before
# we start tapping dots at it.
BRIDGE_SETTLE_SECONDS = CONFIG.warm_start.bridge_settle_seconds


def _sanity(
    physiclaw: "PhysiClaw", calib: "CalibrationState", phone: "PageState"
) -> bool:
    """Run a compact end-to-end tap verification. Returns True iff every
    target was observed by the camera and its tap landed within tolerance.
    """
    from physiclaw.core.calibration.calibrate import validate_calibration

    rig = physiclaw.rig
    cal = rig.calibration
    pct_to_grbl, pct_to_cam, cam_size = cal.pct_to_grbl, cal.pct_to_cam, cal.cam_size
    if pct_to_grbl is None or pct_to_cam is None or cam_size is None:
        # try_resume gates on `loaded.complete` before calling — reaching
        # here with a partial bundle is a programming error.
        raise RuntimeError("_sanity called without a complete calibration bundle")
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
            num_tests=2,
        )
    finally:
        phone.set_mode("bridge")

    total = len(results)
    received = sum(1 for r in results if r.get("error", 999) < 999)
    passed = sum(1 for r in results if r["passed"])
    if total and passed == total:
        log.info(f"--warm-start: sanity passed ({passed}/{total} taps)")
        return True
    if received == 0:
        log.error(
            "--warm-start: sanity — no taps registered. "
            "Is the phone's /bridge page open and foregrounded?"
        )
    elif any(r.get("camera_observed") is False for r in results):
        log.error(
            f"--warm-start: camera could not locate all calibration dots "
            f"({passed}/{total} checks passed, {received}/{total} touches received). "
            "Check the bridge page, camera exposure and framing.",
            extra={"console": True},
        )
    else:
        log.error(
            f"--warm-start: sanity — {passed}/{total} checks passed "
            f"({received}/{total} touches received). Calibration looks stale "
            f"(arm, phone, or camera likely moved since last setup).",
            extra={
                "console_message": f"Calibration check failed ({passed}/{total} taps) — run `physiclaw setup hardware`"
            },
        )
    return False


def _load_resume_calibration(verify: bool) -> "Calibration | None":
    """Read the saved verification while the caller owns the rig lock."""
    from physiclaw.core.calibration.state import BUNDLE_PATH, Calibration

    flag = resume_flag(verify)
    loaded = Calibration.load()
    if loaded is None:
        if BUNDLE_PATH.exists():
            # The file is there but didn't parse (corrupt, or an
            # incompatible schema version) — a different fix than
            # "run setup for the first time".
            log.error(
                f"{flag}: calibration bundle on disk is unreadable or "
                "incompatible — recalibrate with `physiclaw setup hardware`"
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
        # Gate BEFORE any state lands in the session: an incomplete
        # bundle must not leak a stale viewport shift / screen dimension
        # into the live calib state the interactive wizard then runs
        # against.
        log.error(
            f"{flag}: bundle on disk is incomplete",
            extra={
                "console_message": "Saved calibration is incomplete — run `physiclaw setup hardware`"
            },
        )
        return None
    if not loaded.validated:
        log.error("%s: saved calibration has not passed validation — run setup", flag)
        return None
    if not loaded.assistive_touch_verified:
        log.error("%s: saved AssistiveTouch setup is unverified — run setup", flag)
        return None
    return loaded


def _phone_dimensions_match(saved: dict | None, reported: dict | None) -> bool:
    """Compare the viewport and physical screen fields recorded by both versions."""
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


def try_resume(
    cam_index_override: int | None,
    *,
    verify: bool = True,
    physiclaw: "PhysiClaw",
    calib: "CalibrationState",
    phone: "PageState",
) -> bool:
    """Connect hardware, run sanity, flip ready if everything holds.

    Camera index comes from ``--cam-index`` if provided, else from
    ``bundle.cam_index``, else 0.

    ``verify=False`` (``--hot-start``) trusts the resting-position
    invariant outright: the bridge wait, the sanity tap, and the final
    home-screen swipe are all skipped, so the phone is never touched and
    the server is ready as soon as hardware reconnects.

    The assembled state objects come in as parameters (the caller,
    ``cli/server.py``, passes the default assembly's) — no back-import
    into ``core.server.app``, so this runs against fakes in tests.

    Returns True on success; False (with a logged reason) if the bundle
    is incomplete, hardware reconnect fails, or sanity doesn't pass.
    The caller exits non-zero so the user can fall back to plain
    ``uv run physiclaw`` + ``setup.py``.
    """
    flag = resume_flag(verify)
    rig = physiclaw.rig
    # Setup can invalidate the saved verification. Read it under the same
    # lock that protects installing the mappings and re-pinning the arm.
    with rig.locked():
        cal = _load_resume_calibration(verify)
        if cal is None:
            return False
        cam_index = (
            cam_index_override
            if cam_index_override is not None
            else (cal.cam_index if cal.cam_index is not None else 0)
        )
        shift = cast("ViewportShift", cal.viewport_shift)
        with calib.lock:
            if not _phone_dimensions_match(
                cal.screen_dimension, calib.screen_dimension
            ):
                return False
            try:
                rig.assistive_touch.compute_at_screen_pos(shift)
            except ValueError as exc:
                log.error("%s: %s", flag, exc)
                return False
            if calib.screen_dimension is None:
                calib.screen_dimension = cal.screen_dimension
            calib.viewport_shift = shift
        cal.validated = False
        cal.assistive_touch_verified = False
        rig.calibration = cal
        try:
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

            # The camera may have negotiated a different resolution than the
            # bundle was calibrated at (e.g. the [camera] config changed, or the
            # default moved). Same aspect → the 0-1 mapping holds, adopt the live
            # pixel size; different aspect → the mapping is broken, recalibrate.
            cam = rig.cam
            if cam is None:  # connect_camera above succeeded, so the handle is set
                raise RuntimeError(f"{flag}: camera missing after connect")
            live = cam.peek()
            if live is None:
                log.error(
                    f"{flag}: camera produced no frame",
                    extra={
                        "console_message": "Camera returned no image — check USB and power, then restart PhysiClaw"
                    },
                )
                return False
            live_h, live_w = live.shape[:2]
            if not cal.reconcile_cam_size((live_w, live_h)):
                log.error(
                    f"{flag}: capture aspect ratio changed since calibration "
                    "— run `physiclaw` setup again",
                    extra={
                        "console_message": "Camera framing changed — run `physiclaw setup hardware`"
                    },
                )
                return False

            # The tip rests at the park spot, not the calibrated origin that
            # arm.setup() just assumed — re-pin the frame from it (see
            # restore_park_origin). The sanity tap below catches the cases where
            # the tip didn't hold that spot (killed mid-move, power yank, arm
            # bumped).
            rig.restore_park_origin()
            if verify:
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
                            f"{flag}: /bridge page not polling within "
                            f"{BRIDGE_WAIT_TIMEOUT}s — open or refresh /bridge on the phone."
                        )
                        return False
                else:
                    log.info(f"{flag}: non-interactive; running sanity immediately")

                if not _phone_dimensions_match(
                    cal.screen_dimension, calib.screen_dimension
                ):
                    return False
                cal.begin_validation()
                if not _sanity(physiclaw, calib, phone):
                    # _sanity logged the specific diagnosis.
                    return False
            else:
                log.info(
                    f"{flag}: trusting the parked arm — skipping bridge wait, "
                    "sanity tap, and home-screen swipe"
                )
        finally:
            # Mirror engaged()'s exit: auto-park restores the resting spot on
            # every path. park() itself refuses a frame that was never
            # re-pinned (the exact hazard the lock span prevents), so no
            # gate is needed here. locked() releases the lock after this;
            # The return-home step below takes engaged() itself.
            try:
                rig.park()
            except Exception:
                log.exception(f"{flag}: auto-park after resume failed")
                parked = False
            else:
                parked = True
        if not parked:
            if not verify:
                cal.begin_validation()
            return False
        if not _phone_dimensions_match(cal.screen_dimension, calib.screen_dimension):
            return False
        cal.cam_index = cam_index
        if verify:
            # Reissue the saved verdict only after the check and park both
            # finished. A failed or interrupted check must survive a restart.
            cal.save_validated(assistive_touch_verified=True)
        else:
            cal.validated = True
            cal.assistive_touch_verified = True
    if verify:
        # Match setup.py's final step: send the phone home (swipe from
        # bottom), then flip ready. home_screen's engaged() context auto-parks
        # the arm off-screen on exit, so nothing is hovering over the glass
        # afterward.
        physiclaw.return_home_for_setup()
    # Settle the camera, then flip ready — become_ready owns that order
    # (under --warm-start the home screen is showing — the dark scene that
    # exposes AE failure; under --hot-start whatever's on screen still
    # beats not checking at all). Synchronous is fine: try_resume already
    # runs on a background thread, and the settle half is fail-open +
    # bounded by frame-wait timeouts.
    if not physiclaw.become_ready():
        log.warning(f"{flag}: readiness was not confirmed; retry when hardware is idle")
        return False
    log.info(f"{flag}: resumed from bundle (cam={cam_index}) — MCP tools ready")
    return True
