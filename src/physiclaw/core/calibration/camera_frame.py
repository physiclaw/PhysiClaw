"""Check phone placement and rotation using the same marker frame."""

import logging
import math
import time
from functools import partial
from typing import TypedDict

import cv2
import numpy as np

from physiclaw.common.logger.evidence import record_event
from physiclaw.core.bridge import CalibrationState
from physiclaw.core.geometry.screen import RIGHT_MARKER_PCT, UP_MARKER_PCT
from physiclaw.core.hardware.camera import Camera
from physiclaw.core.vision.blobs import largest_hsv_blob_centroid
from physiclaw.core.vision.colors import CORNER_HSV_RANGES
from physiclaw.core.vision.preprocess import to_hsv
from physiclaw.core.vision.util import check_phone_in_frame

log = logging.getLogger(__name__)

MARKER_TIMEOUT_SECONDS = 5.0


class _MarkerMissing(RuntimeError):
    """The current frame lacks an orientation marker."""


def _pick_rotation_from_markers(
    frame: np.ndarray, viewport_size: tuple[float, float] | None = None
) -> tuple[int, str]:
    """Determine the upright rotation from the blue UP and red RIGHT markers."""
    marker = partial(
        largest_hsv_blob_centroid,
        to_hsv(frame),
        min_area=500,
        morph_op=cv2.MORPH_CLOSE,
        morph_kernel=(15, 15),
    )
    blue, red = CORNER_HSV_RANGES["B"], CORNER_HSV_RANGES["R"]
    up = marker(blue)
    lower, upper = blue[0]
    record_event("camera.up_marker", detected=up, hsv_lower=lower, hsv_upper=upper)
    if up is None:
        raise _MarkerMissing("UP (blue) marker not found")
    right = marker(red)
    record_event("camera.right_marker", detected=right, hsv_ranges=red)
    if right is None:
        raise _MarkerMissing("RIGHT (red) marker not found")
    up_x, up_y = up
    right_x, right_y = right

    log.info("  Blue UP at (%.0f, %.0f), red RIGHT at (%.0f, %.0f)", *up, *right)

    # Image y increases downwards, so positive angles rotate clockwise.
    expected_angle = math.pi / 2
    if viewport_size:
        width, height = viewport_size
        expected_angle = math.atan2(
            (RIGHT_MARKER_PCT[1] - UP_MARKER_PCT[1]) * height,
            (RIGHT_MARKER_PCT[0] - UP_MARKER_PCT[0]) * width,
        )
    observed_angle = math.atan2(right_y - up_y, right_x - up_x)
    quarter_turns = round((expected_angle - observed_angle) / (math.pi / 2)) % 4
    return (
        (-1, "0° — no rotation needed"),
        (cv2.ROTATE_90_CLOCKWISE, "90° clockwise"),
        (cv2.ROTATE_180, "180°"),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, "90° counter-clockwise"),
    )[quarter_turns]


def _wait_for_markers(
    cam: Camera, viewport: tuple[float, float] | None
) -> tuple[np.ndarray, int, str]:
    """Require both markers in the same fresh frame."""
    deadline = time.monotonic() + MARKER_TIMEOUT_SECONDS
    reason = "Camera read failed"
    while (remaining := deadline - time.monotonic()) > 0:
        frame = cam.raw_frame(next_timeout=remaining)
        if time.monotonic() >= deadline:
            break
        if frame is None:
            raise RuntimeError("Camera read failed — is the camera connected?")
        try:
            rotation, label = _pick_rotation_from_markers(frame, viewport)
        except _MarkerMissing as exc:
            reason = str(exc)
            continue
        if time.monotonic() < deadline:
            return frame, rotation, label
        reason = "Late marker frame"
        break
    raise RuntimeError(f"{reason} (timed out after {MARKER_TIMEOUT_SECONDS:g}s)")


class FrameCalibration(TypedDict):
    rotation: int
    rotation_name: str
    setup_ok: bool
    issues: list[str]
    coverage: float
    aspect_ratio: float
    image_size: list[int]
    phone_region: list[int]


def calibrate_camera_frame(cam: Camera, cal: CalibrationState) -> FrameCalibration:
    """Measure phone placement and determine the camera rotation."""
    log.info(
        "═══ Camera frame calibration ═══",
        extra={
            "event": "calibration.started",
            "console": True,
            "console_message": "Calibration: checking camera alignment",
        },
    )
    cal.set_phase("markers")
    dimension = cal.screen_dimension or {}
    width, height = dimension.get("viewport_width"), dimension.get("viewport_height")
    viewport = (width, height) if width and height else None
    frame, rotation, rot_label = _wait_for_markers(cam, viewport)
    checks = check_phone_in_frame(frame)
    record_event("camera.frame_checks", checks=checks)
    # Setup clients already display placement warnings.
    log.info(
        f"  ✓ Camera frame: rotation={rot_label}, setup_ok={checks['ok']}",
        extra={
            "event": "calibration.checked",
            "console": checks["ok"],
            "console_message": "Camera alignment ready",
        },
    )
    return {
        "rotation": rotation,
        "rotation_name": rot_label,
        "setup_ok": checks["ok"],
        "issues": checks["issues"],
        "coverage": checks["coverage"],
        "aspect_ratio": checks["aspect_ratio"],
        "image_size": checks["image_size"],
        "phone_region": checks["phone_region"],
    }
