"""Camera frame calibration — physical setup check + software rotation.

One overhead frame drives both halves of the step: a physical
camera-setup diagnostic (phone shape, coverage, edge straightness via
``check_phone_in_frame``) and the software frame-rotation code. The
page shows a blue UP and a red RIGHT marker; their relative positions
in the raw frame tell us which cv2 rotation uprights the camera view,
so every later frame grab (camera mapping, validation, runtime vision)
can rotate first and treat the image as canonical portrait.
"""

import logging
import math
import time

import cv2
import numpy as np

from physiclaw.common.logger.evidence import record_event
from physiclaw.core.bridge import CalibrationState
from physiclaw.core.geometry.screen import RIGHT_MARKER_PCT, UP_MARKER_PCT
from physiclaw.core.hardware.camera import Camera
from physiclaw.core.vision.blobs import find_largest_hsv_blob
from physiclaw.core.vision.colors import red_ranges
from physiclaw.core.vision.util import check_phone_in_frame

log = logging.getLogger(__name__)


def _pick_rotation_from_markers(
    frame: np.ndarray, viewport_size: tuple[float, float] | None = None
) -> tuple[int, str]:
    """Locate blue UP and red RIGHT markers, derive the cv2 rotation code.

    Returns (rotation_code, human_label). Rotation is -1 (none) or one of
    cv2.ROTATE_{90_CLOCKWISE, 180, 90_COUNTERCLOCKWISE}. Raises if either
    marker is missing.
    """

    def _blob(
        lower: list[int], upper: list[int] | None = None
    ) -> tuple[float, float] | None:
        return find_largest_hsv_blob(
            frame,
            lower,
            upper,
            min_area=500,
            morph_op=cv2.MORPH_CLOSE,
            morph_kernel=(15, 15),
        )

    # UP = blue (#2563eb → H≈110). RIGHT = red (#ef4444), which straddles the
    # 0/180 hue seam — red_ranges covers both ends, since the camera commonly
    # renders the on-screen red near the high end (H≈175), not near 0.
    up = _blob([100, 80, 80], [130, 255, 255])
    record_event(
        "camera.up_marker",
        detected=up,
        hsv_lower=[100, 80, 80],
        hsv_upper=[130, 255, 255],
    )
    if up is None:
        raise RuntimeError("UP (blue) marker not found")
    right = _blob(red_ranges(80, 80))
    record_event("camera.right_marker", detected=right, hsv_ranges=red_ranges(80, 80))
    if right is None:
        raise RuntimeError("RIGHT (red) marker not found")
    up_x, up_y = up
    right_x, right_y = right

    log.info(
        f"  Blue UP at ({up_x:.0f}, {up_y:.0f}), red RIGHT at ({right_x:.0f}, {right_y:.0f})"
    )

    # The red marker is below AND to the right of blue. Compare the
    # observed angle to their actual rendered separation when known.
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


def calibrate_camera_frame(cam: Camera, cal: CalibrationState) -> dict:
    """Camera frame calibration — physical setup check + rotation code.

    One overhead frame drives both:
      - physical camera-setup diagnostic (shape, coverage, edge straightness),
      - software rotation code picked from the UP/RIGHT markers.

    Returns ``{"rotation", "rotation_name", "setup_ok", "issues",
              "coverage", "aspect_ratio", "image_size", "phone_region"}``.
    """
    log.info(
        "═══ Camera frame calibration ═══",
        extra={
            "event": "calibration.started",
            "console": True,
            "console_message": "Calibration: checking camera alignment",
        },
    )
    cal.set_phase("markers")
    time.sleep(1.0)

    frame = cam.raw_frame()
    if frame is None:
        raise RuntimeError("Camera read failed — is the camera connected?")

    checks = check_phone_in_frame(frame)
    record_event("camera.frame_checks", checks=checks)
    dimension = cal.screen_dimension or {}
    width, height = dimension.get("viewport_width"), dimension.get("viewport_height")
    viewport = (width, height) if width and height else None
    rotation, rot_label = _pick_rotation_from_markers(frame, viewport)
    # The CLI/browser setup surfaces the returned issues as warnings. Keep
    # advisory checks in server diagnostics instead of duplicating them as
    # production warnings; actual capture/marker failures still raise.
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
