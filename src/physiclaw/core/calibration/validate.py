"""Check the camera and arm against the same on-screen targets.

Setup requires three of five fixed targets. Warm start requires both
random targets. Each target must pass both the camera and touch checks.
If the camera misses, the arm still taps the known position for diagnosis.

The optional edge trace lets the operator check alignment at the bezel.
"""

import logging
import math
import random
import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import NotRequired, TypedDict

import cv2
import numpy as np

from physiclaw.common.logger.evidence import record_event
from physiclaw.core.bridge import CalibrationState
from physiclaw.core.calibration._common import (
    _tap_and_read,
    require_screen_dimension,
    require_viewport_shift,
    screen_target,
)
from physiclaw.core.calibration.transforms import PARK_PCT, ScreenTransforms
from physiclaw.core.geometry import apply_homography, validate_affine
from physiclaw.core.geometry.screen import (
    require_same_camera_aspect,
    validate_screen_mapping,
)
from physiclaw.core.hardware.arm import StylusArm
from physiclaw.core.hardware.camera import Camera
from physiclaw.core.vision.colors import CAMERA_ORANGE_HSV_RANGE
from physiclaw.core.vision.grid_detect import (
    detect_orange_dot as _detect_orange_dot,
)

log = logging.getLogger(__name__)

# Limit the search radius to 15% of the shorter frame side to avoid reflections.
DOT_MATCH_MAX_DIST_FRAC = 0.15

# Check the center and four quadrants, extending past the red-dot columns.
# Avoid the AssistiveTouch button and the unsafe area near the bezel.
SETUP_TARGETS = (
    (0.23, 0.23),
    (0.77, 0.77),
    (0.23, 0.77),
    (0.77, 0.23),
    (0.5, 0.5),
)
SETUP_MIN_PASSED = 3
WARM_START_TARGET_COUNT = 2


class ValidationResult(TypedDict):
    expected: tuple[float, float]
    actual: NotRequired[tuple[float, float]]
    camera_pct: NotRequired[tuple[float, float]]
    error: float
    camera_observed: bool
    passed: bool


@dataclass(frozen=True)
class ValidationSummary:
    passed: int
    total: int
    minimum_passed: int
    accepted: bool


def summarize_validation(
    results: Collection[ValidationResult], *, expected: int = len(SETUP_TARGETS)
) -> ValidationSummary:
    """Require a complete round. Only the five-target setup allows misses."""
    total = len(results)
    passed = sum(1 for result in results if result["passed"])
    minimum = SETUP_MIN_PASSED if expected == len(SETUP_TARGETS) else expected
    accepted = total == expected and passed >= minimum
    return ValidationSummary(passed, total, minimum, accepted)


def _back_project_dot(
    transforms: ScreenTransforms,
    detected_px: tuple[float, float],
    frame_size: tuple[int, int],
    expected_screen: tuple[float, float],
    max_error: float,
    test_number: int,
) -> tuple[float, float] | None:
    """Accept a detection only when it lands on screen within the target tolerance."""
    width, height = frame_size
    camera_x, camera_y = detected_px[0] / width, detected_px[1] / height
    log.info(
        f"    2. Camera: detected dot at pixel ({detected_px[0]:.0f}, {detected_px[1]:.0f}) "
        f"→ camera 0-1 ({camera_x:.3f}, {camera_y:.3f})"
    )
    # A reflection outside the screen can lie on the inverse mapping's horizon.
    try:
        x, y = apply_homography(transforms.cam_to_pct(), camera_x, camera_y)
    except ValueError as exc:
        log.warning("    3. Cannot back-project detected dot: %s", exc)
        return None

    log.info(f"    3. Mapping B⁻¹: camera 0-1 → screen ({x:.3f}, {y:.3f})")
    # Check the camera error before moving the arm. An inaccurate tap could
    # otherwise cancel a camera error and make the target appear to pass.
    on_screen = 0 <= x <= 1 and 0 <= y <= 1
    error = math.dist((x, y), expected_screen)
    if on_screen and error < max_error:
        return x, y

    reason = "outside_tolerance" if on_screen else "offscreen"
    log.warning(
        "    3. Back-projection (%.3f, %.3f) is %s — using known position",
        x,
        y,
        "too far from target" if on_screen else "off-screen",
    )
    record_event(
        "validation.fallback",
        test=test_number,
        reason=f"camera_back_projection_{reason}",
        allowed_screen_range=[0.0, 1.0],
        error=error,
        maximum_error=max_error,
    )
    return None


def _run_validation_test(
    i: int,
    num_tests: int,
    arm: StylusArm,
    cam: Camera,
    cal: CalibrationState,
    rotation: int,
    transforms: ScreenTransforms,
    max_error: float,
) -> ValidationResult:
    """One validation round: dot → detect → back-project → tap → compare.

    Returns the result dict appended to ``validate_calibration``'s list —
    either the full pass/fail record or the no-touch failure record.
    """
    log.info(f"  ── Test {i + 1}/{num_tests} ──")

    if num_tests == len(SETUP_TARGETS):
        vp_x, vp_y = SETUP_TARGETS[i]
    else:
        vp_x = round(0.2 + random.random() * 0.6, 3)
        vp_y = round(0.2 + random.random() * 0.6, 3)

    # Expected position in screenshot 0-1 (for comparison with touch results)
    expected_screen = screen_target(cal, vp_x, vp_y)
    expected_x, expected_y = expected_screen

    # 1. Show orange dot (bridge.html renders in viewport space)
    cal.set_phase("dot", dot_x=vp_x, dot_y=vp_y)
    time.sleep(0.5)
    log.info(
        f"    1. Dot placed at viewport ({vp_x:.3f}, {vp_y:.3f}) → "
        f"expected screen ({expected_x:.3f}, {expected_y:.3f})"
    )

    # 2. Camera detects orange dot
    # Park arm first so it doesn't occlude — the canonical off-phone spot.
    arm.rapid_to(*transforms.pct_to_grbl_mm(*PARK_PCT))
    arm.wait_idle()
    time.sleep(0.3)

    cam_w, cam_h = transforms.cam_size
    frame = cam.raw_frame()
    if frame is not None:
        if rotation >= 0:
            frame = cv2.rotate(frame, rotation)
        cam_h, cam_w = frame.shape[:2]
        require_same_camera_aspect(transforms.cam_size, (cam_w, cam_h))

    # Search near the predicted position so a larger reflection cannot win.
    exp_cam_x, exp_cam_y = apply_homography(
        transforms.pct_to_cam, expected_x, expected_y
    )
    expected_px = (exp_cam_x * cam_w, exp_cam_y * cam_h)
    max_dist = DOT_MATCH_MAX_DIST_FRAC * min(cam_w, cam_h)
    detected = (
        _detect_orange_dot(frame, near=expected_px, max_dist=max_dist)
        if frame is not None
        else None
    )

    observed_screen = None
    if detected is not None:
        observed_screen = _back_project_dot(
            transforms, detected, (cam_w, cam_h), expected_screen, max_error, i + 1
        )
    else:
        log.warning("    No usable orange dot — falling back to known position")

    camera_observed = observed_screen is not None
    tap_x, tap_y = observed_screen or expected_screen
    record_event(
        "validation.camera_observation",
        test=i + 1,
        viewport_target=[vp_x, vp_y],
        expected_screen=[expected_x, expected_y],
        expected_camera_pixels=expected_px,
        detected_camera_pixels=detected,
        maximum_match_distance_px=max_dist,
        orange_hsv_range=CAMERA_ORANGE_HSV_RANGE,
        rotation=rotation,
        camera_size=(cam_w, cam_h),
        fallback=not camera_observed,
    )

    # 4. Mapping A: screen pct → GRBL mm
    gx, gy = transforms.pct_to_grbl_mm(tap_x, tap_y)
    log.info(
        f"    4. Mapping A: screen ({tap_x:.3f}, {tap_y:.3f}) → "
        f"arm ({gx:.1f}, {gy:.1f})mm"
    )

    # 5. Arm taps — the same move/flush/tap/retry cycle every other
    # step uses (re-fire the solenoid on miss; no depth to bump).
    touch = _tap_and_read(arm, cal, gx, gy)
    record_event(
        "validation.touch",
        test=i + 1,
        screen_target=[tap_x, tap_y],
        arm_target_mm=[gx, gy],
        observed_touch=touch,
        camera_observed=camera_observed,
    )

    if touch is None:
        log.warning("    5. Tap: FAILED — no touch registered after 4 attempts")
        return {
            "expected": (expected_x, expected_y),
            "error": 999.0,
            "camera_observed": camera_observed,
            "passed": False,
        }

    # 6. Compare in screenshot 0-1 space
    actual_x, actual_y = touch["x"], touch["y"]
    error = math.dist((actual_x, actual_y), expected_screen)
    # A diagnostic tap at the known position always fails the camera check.
    passed = camera_observed and error < max_error
    record_event(
        "validation.verdict",
        test=i + 1,
        expected_screen=[expected_x, expected_y],
        actual_screen=[actual_x, actual_y],
        error=error,
        maximum_error=max_error,
        camera_observed=camera_observed,
        passed=passed,
        coordinate_space="screenshot_normalized_0_1",
    )

    log.info(f"    5. Tap: touch at screen ({actual_x:.3f}, {actual_y:.3f})")
    log.info(
        f"    6. Error: {error:.4f} (expected ({expected_x:.3f}, {expected_y:.3f}), "
        f"actual ({actual_x:.3f}, {actual_y:.3f})) → "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return {
        "expected": (round(expected_x, 3), round(expected_y, 3)),
        "actual": (round(actual_x, 3), round(actual_y, 3)),
        "camera_pct": (round(tap_x, 3), round(tap_y, 3)),
        "error": round(error, 4),
        "camera_observed": camera_observed,
        "passed": passed,
    }


def validate_calibration(
    arm: StylusArm,
    cam: Camera,
    cal: CalibrationState,
    rotation: int,
    pct_to_grbl: np.ndarray,
    pct_to_cam: np.ndarray,
    cam_size: tuple[int, int] = (1920, 1080),
    num_tests: int = len(SETUP_TARGETS),
    max_error: float = 0.015,
) -> list[ValidationResult]:
    """Compare the detected dot and the reported touch to the displayed target.

    Both distances must be strictly below ``max_error`` in normalized screenshot
    coordinates. Setup uses five fixed targets. Other counts use random targets.
    """
    log.info(
        "═══ Full-chain validation ═══",
        extra={
            "event": "calibration.checking",
            "console": True,
            "console_message": "Checking camera and tap accuracy…",
        },
    )
    log.info(f"  Goal: end-to-end test of both mappings — {num_tests} positions")
    log.info(
        "  Chain: dot on screen → camera detect → Mapping B⁻¹ → Mapping A → arm tap → touch"
    )
    log.info(
        f"  Camera and touch errors must each be < {max_error} in screen 0-1 space"
    )

    # Same precondition as the fits: comparisons must happen in the
    # canonical screenshot 0-1 space, never raw viewport 0-1.
    require_viewport_shift(cal)
    require_screen_dimension(cal)
    validate_affine(pct_to_grbl)
    validate_screen_mapping(pct_to_cam)

    transforms = ScreenTransforms(pct_to_grbl, pct_to_cam, cam_size)
    results = [
        _run_validation_test(
            i, num_tests, arm, cam, cal, rotation, transforms, max_error
        )
        for i in range(num_tests)
    ]

    arm.return_to_origin()
    summary = summarize_validation(results, expected=num_tests)
    log.log(
        logging.INFO if summary.accepted else logging.WARNING,
        f"  Validation done: {summary.passed}/{num_tests} targets passed",
        extra={
            "event": "calibration.checked",
            "console": True,
            "console_message": (
                "Calibration check passed."
                if summary.accepted
                else "Calibration check failed."
            ),
        },
    )
    return results


def trace_screen_edge(arm: StylusArm, cal: ScreenTransforms) -> None:
    """Trace the phone screen border clockwise for visual verification.

    Moves the arm to 8 edge points (top-center → top-right → right-center
    → bottom-right → bottom-center → bottom-left → left-center → top-left
    → back to top-center), pausing 2s at each. Then returns to center.
    Used after `validate_calibration` so the user can visually confirm the
    arm follows the actual screen edges.
    """
    check_points = [
        (0.50, 0, "top center"),
        (1, 0, "top right"),
        (1, 0.50, "right center"),
        (1, 1, "bottom right"),
        (0.50, 1, "bottom center"),
        (0, 1, "bottom left"),
        (0, 0.50, "left center"),
        (0, 0, "top left"),
        (0.50, 0, "top center"),  # close the loop
    ]
    arm.return_to_origin()
    log.info("Tracing phone edge clockwise...")
    for x_pct, y_pct, label in check_points:
        gx, gy = cal.pct_to_grbl_mm(x_pct, y_pct)
        log.info(f"  → {label} ({x_pct}, {y_pct}) = GRBL ({gx:.2f}, {gy:.2f})")
        arm.rapid_to(gx, gy)
        arm.wait_idle()
        time.sleep(2)

    arm.return_to_origin()
    log.info("Edge trace done")
