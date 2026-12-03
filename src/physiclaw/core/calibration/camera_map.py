"""Camera ↔ screen mapping (Mapping B) — 15 red dots → affine.

The phone shows 15 red dots at the same canonical grid positions the
arm tapped; detecting them in a rotated camera frame and fitting an
affine gives screen 0-1 → camera 0-1. Two robustness layers turn a
silently-wrong fit into a loud retry: the screen is first fenced off
via the RGBM corner blocks (an off-screen reflection can't masquerade
as a dot), and every candidate affine must agree with the dot positions
and with the fitted homography at the screen corners.
"""

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from physiclaw.common.config import CONFIG
from physiclaw.common.logger.evidence import record_event
from physiclaw.core.bridge import CalibrationState
from physiclaw.core.calibration._common import (
    grid_positions,
    require_screen_dimension,
    require_viewport_shift,
    screen_target,
)
from physiclaw.core.calibration.state import ROTATION_NAMES
from physiclaw.core.geometry import validate_affine
from physiclaw.core.geometry.screen import (
    require_same_camera_aspect,
    screen_in_camera_frame,
)
from physiclaw.core.hardware import exposure, focus
from physiclaw.core.hardware.camera import Camera
from physiclaw.core.vision.grid_detect import (
    detect_red_dots,
    detect_screen_corners,
    screen_polygon,
    sort_dots_to_grid,
)
from physiclaw.core.vision.preprocess import grayscale
from physiclaw.core.vision.quality import NORMALIZED_WIDTH, assess, laplacian_variance

log = logging.getLogger(__name__)

# Mapping B acceptance gates — turn a silently-wrong fit into a loud retry.
# A correct grid reprojects every dot to within a few px; a mis-corresponded
# one lands a full row/column away, so these cleanly separate good from bad
# while tolerating lens distortion and the mild perspective an affine can't
# model.
GRID_FIT_MIN_INLIERS = 14  # of 15; RANSAC homography @ 0.01 screen-0-1
GRID_FIT_MAX_RESIDUAL = 0.04  # max affine reprojection error, camera 0-1
# The dots cover the middle of the viewport. At the extrapolated screenshot
# corners allow twice the 0.015 screen-space tap tolerance for centroid noise.
GRID_FIT_MAX_CORNER_ERROR = 0.03
# Outward margin on the corner-bounded screen polygon, as a fraction of the
# shorter frame side — generous enough never to clip a real grid dot.
SCREEN_POLY_MARGIN_FRAC = 0.05


@dataclass
class _ScreenRegion:
    """The corner fence in normalized coordinates of the rotated capture."""

    frame_size: tuple[int, int] | None = None
    polygon: np.ndarray | None = None

    def pixels(self, frame: np.ndarray) -> np.ndarray | None:
        h, w = frame.shape[:2]
        if self.frame_size is None:
            # The corner capture may have failed; the first usable frame
            # then establishes the mode for the rest of this mapping run.
            self.frame_size = (w, h)
        require_same_camera_aspect(self.frame_size, (w, h))
        return None if self.polygon is None else self.polygon * (w, h)


def _capture_corner_polygon(
    cam: Camera, rotation: int
) -> tuple[tuple[int, int] | None, np.ndarray | None]:
    """Measure the rotated capture size and optional four-corner fence in pixels."""
    f = cam.raw_frame()
    if f is None:
        return None, None
    frame = cv2.rotate(f, rotation) if rotation >= 0 else f
    corners = detect_screen_corners(frame)
    margin = min(frame.shape[:2]) * SCREEN_POLY_MARGIN_FRAC
    poly = screen_polygon(corners, margin=margin) if len(corners) == 4 else None
    if poly is not None and (len(poly) != 4 or cv2.contourArea(poly) <= 0):
        poly = None
    record_event(
        "camera.screen_region",
        rotation=rotation,
        corners=corners,
        polygon=poly,
        margin_px=margin,
        gate_active=poly is not None,
    )
    log.info(
        f"  Screen corners: detected {len(corners)} "
        f"→ {'polygon gate active' if poly is not None else 'no gate (need 4 corners)'}"
    )
    h, w = frame.shape[:2]
    return (w, h), poly


def _detect_screen_region(cam: Camera, rotation: int) -> np.ndarray | None:
    """The screen polygon in rotated camera pixels, as exposed by the calibration facade."""
    _, polygon = _capture_corner_polygon(cam, rotation)
    return polygon


def _mask_outside(frame: np.ndarray, poly: np.ndarray | None) -> np.ndarray:
    """Black out everything outside ``poly`` so off-screen reflections can't be
    detected as dots. No-op when ``poly`` is None."""
    if poly is None:
        return frame
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    return cv2.bitwise_and(frame, frame, mask=mask)


def _focus_region(frame: np.ndarray, poly: np.ndarray | None) -> np.ndarray:
    """The screen's bounding rectangle (from the corner-block fence), or
    the full frame when the fence is absent — the dark desk around the
    phone would dilute the sharpness statistic."""
    if poly is None:
        return frame
    x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
    height, width = frame.shape[:2]
    return frame[
        max(0, y) : min(height, max(0, y + h)), max(0, x) : min(width, max(0, x + w))
    ]


def _record_focus_fallback(
    reason: str,
    *,
    status: str = "failed",
    value: float | None = None,
    pinned: bool = False,
) -> None:
    record_event(
        "camera.focus_result",
        summarize=True,
        status=status,
        reason=reason,
        value=value,
        pinned=pinned,
        fallback="autofocus_requested",
    )


def _pin_focus(
    cam: Camera, rotation: int, screen: _ScreenRegion | None
) -> float | None:
    """Search and verify a focus peak before measuring the dot grid."""
    # Release any previous pin so AF can converge again. Clearing its
    # remembered value also prevents reconnect from replaying it mid-step.
    cam.unlock_focus()
    if not cam.focus_lockable:
        _record_focus_fallback("focus_controls_unavailable", status="skipped")
        log.info("  Focus pin: focus control unavailable — no position saved")
        return None

    def meter() -> float | None:
        if not cam.wait_frames(focus.SETTLE_FRAMES, timeout=5.0):
            record_event(
                "camera.focus_meter",
                summarize=True,
                status="failed",
                reason="frame_settle_timeout",
                settle_frames=focus.SETTLE_FRAMES,
                timeout_seconds=5.0,
                frame_id=None,
                input_artifact_id=None,
            )
            log.debug("  Focus meter: no frames within 5s — meter aborts")
            return None
        f = cam.raw_frame()
        if f is None:
            record_event(
                "camera.focus_meter",
                summarize=True,
                status="failed",
                reason="frame_unavailable",
                frame_id=None,
                input_artifact_id=None,
            )
            log.debug("  Focus meter: reader returned no frame — meter aborts")
            return None
        frame = cv2.rotate(f, rotation) if rotation >= 0 else f
        poly = screen.pixels(frame) if screen is not None else None
        region = _focus_region(frame, poly)
        if region.size == 0:
            record_event(
                "camera.focus_meter",
                summarize=True,
                status="failed",
                reason="empty_focus_crop",
                rotation=rotation,
                screen_polygon=poly,
                crop_shape=list(region.shape),
            )
            return None
        gray = grayscale(region)
        score = laplacian_variance(gray)
        record_event(
            "camera.focus_meter",
            sharpness=score,
            screen_polygon=poly,
            crop_shape=list(region.shape),
            rotation=rotation,
            metric="variance_of_laplacian",
            normalized_width_px=NORMALIZED_WIDTH,
            crop_method="clipped_screen_polygon_bounding_rectangle"
            if poly is not None
            else "full_frame",
            settle_frames=focus.SETTLE_FRAMES,
        )
        # The caller reports the focus verdict after metering.
        # Guarded: the full-res median costs more than the (downscaled)
        # sharpness measurement it decorates.
        if log.isEnabledFor(logging.DEBUG):
            log.debug(
                "  Focus meter: screen crop — sharpness %.1f, median luma %.0f",
                score,
                float(np.median(gray)),
            )
        return score

    bounds = cam.focus_search_range
    record_event("camera.focus_search", bounds=bounds)
    if bounds is None:
        _record_focus_fallback("manual_focus_range_unavailable", status="skipped")
        log.info("  Manual focus range unavailable — no position saved")
        return None
    value = focus.search(bounds, meter, cam.apply_focus, cam.unlock_focus)
    if value is None or not cam.focus_pinned:
        _record_focus_fallback(
            "search_not_verified" if value is None else "focus_pin_lost",
            value=value,
            pinned=cam.focus_pinned,
        )
        cam.unlock_focus()
        log.warning(
            "  Focus search did not verify a position — autofocus requested",
            extra={
                "console_message": "Camera focus could not be pinned — autofocus requested"
            },
        )
        return None
    record_event("camera.focus_result", status="succeeded", value=value, pinned=True)
    log.info(f"  ✓ Focus position verified @ {value:g}")
    return value


def _fit_grid_mapping(
    screen_pcts: np.ndarray, camera_01: np.ndarray
) -> tuple[np.ndarray | None, int, float]:
    """Fit screen 0-1 → camera 0-1 affine and score the correspondence.

    Returns (pct_to_cam, inliers, max_residual). ``pct_to_cam`` is None when the
    fit fails or its full-screen corners disagree with the homography.
    ``inliers`` counts RANSAC-homography agreements (a
    wrong correspondence falls out as an outlier); ``max_residual`` is the
    largest affine reprojection error in camera 0-1 — it catches a fit too
    skewed for an affine, or a swapped dot the homography still tolerated.
    """
    cam_to_screen, mask = cv2.findHomography(camera_01, screen_pcts, cv2.RANSAC, 0.01)
    inliers = int(mask.sum()) if mask is not None else 0
    pct_to_cam, _ = cv2.estimateAffine2D(screen_pcts, camera_01)
    if pct_to_cam is None:
        return None, inliers, float("inf")
    try:
        validate_affine(pct_to_cam)
    except (ValueError, np.linalg.LinAlgError):
        return None, inliers, float("inf")
    proj = (pct_to_cam @ np.c_[screen_pcts, np.ones(len(screen_pcts))].T).T
    max_res = float(np.max(np.linalg.norm(proj - camera_01, axis=1)))
    if cam_to_screen is None or inliers < GRID_FIT_MIN_INLIERS:
        return None, inliers, max_res

    # A tilted phone's grid can fit both models well in the middle, yet the
    # affine can place a control near the bezel several icon widths away.
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    cam_corners = corners @ pct_to_cam[:, :2].T + pct_to_cam[:, 2]
    projected = np.c_[cam_corners, np.ones(4)] @ cam_to_screen.T
    depth = projected[:, 2:]
    corner_error = float("inf")
    if np.all(depth > 0) or np.all(depth < 0):
        corner_error = float(
            np.max(np.linalg.norm(projected[:, :2] / depth - corners, axis=1))
        )
    if not corner_error <= GRID_FIT_MAX_CORNER_ERROR:
        log.warning(
            "    Affine corner error %.4f exceeds %.3f in screenshot coordinates",
            corner_error,
            GRID_FIT_MAX_CORNER_ERROR,
        )
        return None, inliers, max_res
    return pct_to_cam, inliers, max_res


def compute_camera_mapping(
    cam: Camera, cal: CalibrationState, rotation: int
) -> tuple[np.ndarray, tuple[int, int], float | None]:
    """Detect 15 red dots, compute screen 0-1 → camera 0-1 affine.

    Returns (pct_to_cam affine (2,3), cam_size (w, h), cam_focus).
    Affine sides are 0-1 normalized; ``cam_focus`` is the absolute lens
    position pinned on the calibration page (None when the rig can't
    lock or the pin didn't verify — see `_pin_focus`).

    Robustness: the screen is first fenced off via the RGBM corner blocks so an
    off-screen reflection can't masquerade as a dot, and every candidate fit is
    checked against the measured dots and the full-screen corners. A poor fit
    is retried before the step fails.
    """
    log.info(
        "═══ Camera ↔ Screen mapping (Mapping B) ═══",
        extra={
            "event": "calibration.started",
            "console": True,
            "console_message": "Calibration: mapping the camera to the screen",
        },
    )
    log.info("  Goal: compute affine transform from screen 0-1 → camera 0-1")
    expected = len(cal.GRID_COLS_PCT) * len(cal.GRID_ROWS_PCT)

    require_viewport_shift(cal)
    require_screen_dimension(cal)

    # Known grid target positions (frame-independent), in the same row-major
    # order sort_dots_to_grid yields, converted to screenshot 0-1 so
    # Mapping B shares Mapping A's coordinate space.
    screen_pcts = np.array(
        [screen_target(cal, col, row) for col, row in grid_positions(cal)],
        dtype=np.float64,
    )

    try:
        # 1. Fence the screen via the corner blocks (camera is static, so one
        #    capture serves the whole grid pass). A separate frame from the grid:
        #    a corner cluster's red block would otherwise read as a 16th dot.
        cal.set_phase("corners")
        time.sleep(1.0)
        corner_size, corner_polygon = _capture_corner_polygon(cam, rotation)
        screen = _ScreenRegion(corner_size)
        if corner_size is not None and corner_polygon is not None:
            screen.polygon = corner_polygon / corner_size

        # Calibrate focus before the dot grid so a saved position matches
        # the mapping's lens state. The checkerboard supplies the texture
        # needed to judge sharpness (see hardware/focus.py).
        cal.set_phase("focus")
        time.sleep(1.0)
        cam_focus = _pin_focus(cam, rotation, screen)
        pct_to_cam, cam_size = _detect_grid_mapping(
            cam, cal, rotation, screen_pcts, screen, expected
        )
        # The reader can reconnect while verification/grid frames arrive.
        # Sharp pixels alone do not prove that the focus restore succeeded.
        if cam_focus is not None and not cam.focus_pinned:
            _record_focus_fallback("focus_pin_lost_during_mapping", value=cam_focus)
            cam.unlock_focus()
            cam_focus = None
            log.warning(
                "  Focus pin lost during mapping — no position saved",
                extra={
                    "console_message": "Camera focus lock was lost — autofocus requested"
                },
            )
        return pct_to_cam, cam_size, cam_focus
    except BaseException:
        # No mapping was committed: retain no old or new pin. Always try
        # cleanup, even if focus controls became unavailable mid-step.
        try:
            cam.unlock_focus()
        except Exception:
            log.exception("Camera mapping failed; restoring autofocus also failed")
        raise


def _detect_grid_mapping(
    cam: Camera,
    cal: CalibrationState,
    rotation: int,
    screen_pcts: np.ndarray,
    screen: _ScreenRegion,
    expected: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Capture and fit a complete grid under the established lens state."""
    # 2. Grid phase: grab a few fresh frames; accept the first that yields the
    #    full grid inside the screen AND passes the fit-quality gate. Off-screen
    #    reflections are masked out before detection.
    cal.set_phase("grid")
    time.sleep(1.0)
    log.info(
        f"  Phase: grid — phone shows {expected} red dots at known viewport positions"
    )

    best: tuple[np.ndarray, tuple[int, int]] | None = None
    frame = None
    last_dots = 0
    exposure_recovery_attempted = False
    # Four attempts, plus one to check the image after exposure recovery.
    for attempt in range(5):
        if attempt == 4 and not exposure_recovery_attempted:
            break
        f = cam.raw_frame()
        if f is None:
            time.sleep(0.7)
            continue
        frame = cv2.rotate(f, rotation) if rotation >= 0 else f
        screen_poly = screen.pixels(frame)
        dots = detect_red_dots(_mask_outside(frame, screen_poly), expected=expected)
        last_dots = len(dots)
        record_event(
            "camera.grid_detection",
            capture_attempt=attempt + 1,
            expected_dots=expected,
            detected_dots=dots,
            detected_count=len(dots),
            rotation=rotation,
            screen_polygon=screen_poly,
            exposure_recovery_attempted=exposure_recovery_attempted,
        )
        log.info(
            f"  Red dot detection (try {attempt + 1}): "
            f"found {len(dots)}/{expected} dots inside the screen"
        )
        if len(dots) != expected:
            # Recover washed-out dots once, then retry detection and fitting.
            if not exposure_recovery_attempted and cam.exposure_tunable:
                exposure_recovery_attempted = _recover_grid_exposure(
                    cam, frame, rotation, screen
                )
            time.sleep(0.7)
            continue

        frame_h, frame_w = frame.shape[:2]
        camera_pixels = sort_dots_to_grid(
            dots, rows=len(cal.GRID_ROWS_PCT), cols=len(cal.GRID_COLS_PCT)
        )
        camera_01 = camera_pixels.astype(np.float64)
        camera_01[:, 0] /= frame_w
        camera_01[:, 1] /= frame_h

        pct_to_cam, inliers, max_res = _fit_grid_mapping(screen_pcts, camera_01)
        screen_visible = (
            screen_in_camera_frame(pct_to_cam) if pct_to_cam is not None else None
        )
        record_event(
            "camera.grid_fit",
            capture_attempt=attempt + 1,
            screen_points=screen_pcts,
            camera_pixels=camera_pixels,
            camera_normalized=camera_01,
            affine=pct_to_cam,
            inliers=inliers,
            min_inliers=GRID_FIT_MIN_INLIERS,
            max_residual=max_res,
            max_allowed_residual=GRID_FIT_MAX_RESIDUAL,
            full_screen_in_frame=screen_visible,
            coordinate_space="camera_normalized_0_1",
        )
        log.info(
            f"    fit: {inliers}/{expected} homography inliers, "
            f"max reprojection {max_res:.4f} (camera 0-1)"
        )
        if (
            pct_to_cam is not None
            and screen_visible
            and inliers >= GRID_FIT_MIN_INLIERS
            and max_res <= GRID_FIT_MAX_RESIDUAL
        ):
            log.info(
                f"  Camera frame: {frame_w}×{frame_h}px "
                f"(rotation={ROTATION_NAMES.get(rotation, str(rotation))}); "
                f"mapping screenshot 0-1 ↔ camera 0-1"
            )
            best = (pct_to_cam, (frame_w, frame_h))
            break
        log.warning(
            f"    fit rejected (full screen in frame: {screen_visible if screen_visible is not None else 'unverified'}, "
            f"need ≥{GRID_FIT_MIN_INLIERS} inliers and residual ≤{GRID_FIT_MAX_RESIDUAL}) — retrying"
        )
        time.sleep(0.7)

    if frame is None:
        raise RuntimeError("Camera mapping FAILED — camera read failed")
    if best is None:
        raise RuntimeError(
            f"Camera mapping FAILED — no frame produced a clean {expected}-dot "
            f"grid passing the fit gate (last saw {last_dots} dots inside the "
            "screen). Check lighting, focus, the grid page, and that the camera "
            "sees the whole screen straight on."
        )

    pct_to_cam, cam_size = best
    log.info(
        f"  ✓ Camera mapping done: Mapping B ready (screen 0-1 → camera 0-1) "
        f"from {expected} dot pairs, frame {cam_size[0]}×{cam_size[1]}px",
        extra={
            "event": "calibration.completed",
            "console": True,
            "console_message": "Camera calibration complete",
        },
    )
    return pct_to_cam, cam_size


def _recover_grid_exposure(
    cam: Camera, frame: np.ndarray, rotation: int, screen: _ScreenRegion
) -> bool:
    """Recover a washed-out grid; return whether exposure tuning was attempted."""
    crop = _focus_region(frame, screen.pixels(frame))
    if not crop.size:
        return False
    quality = assess(crop)
    record_event(
        "camera.grid_quality", quality=quality, clip_threshold=exposure.TUNE_CLIP_PCT
    )
    if not (quality.blown or quality.clip_pct > exposure.TUNE_CLIP_PCT):
        return False

    def meter():
        if not cam.wait_frames(exposure.SETTLE_FRAMES, timeout=5):
            return None
        raw = cam.raw_frame()
        if raw is None:
            return None
        frame = cv2.rotate(raw, rotation) if rotation >= 0 else raw
        crop = _focus_region(frame, screen.pixels(frame))
        return assess(crop) if crop.size else None

    result = exposure.converge(
        meter,
        cam.set_auto_exposure,
        cam.set_manual_exposure,
        start=CONFIG.camera.exposure,
        prefer_auto=CONFIG.camera.auto_exposure,
        max_exposure=(
            exposure.MAX_EXPOSURE
            if cam.focus_pinned
            else exposure.UNPINNED_MAX_EXPOSURE
        ),
    )
    log.info("  Grid exposure recovery: %s", result.detail)
    record_event("camera.exposure_recovery", result=result)
    return True
