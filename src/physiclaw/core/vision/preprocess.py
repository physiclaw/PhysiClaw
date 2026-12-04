"""Shared frame preprocessing — grayscale/HSV/blur/resize/crop stages.

Every vision module used to re-implement these conversions inline; this
is the one home, so a camera- or codec-level change is a one-place
edit. Parameters deliberately stay per-caller — detection thresholds
elsewhere (change-diff noise floors, blur gates) are tuned against the
exact kernel and size their caller passes, so this module deduplicates
the code, never the tuning. Phone-screen views share the image-size budget
in ``CONFIG.compact.max_image_edge_px``.

Two resize flavors exist because their callers normalize different
dimensions: `resize_to_max_edge` caps the long edge (vision-token cap on
cropped views), `resize_to_width` pins the width (sharpness scores are
only comparable at one working width).
"""

import cv2
import numpy as np

from physiclaw.common.config import CONFIG
from physiclaw.core.geometry.screen import (
    require_same_camera_aspect,
    screen_corners,
    validate_screen_mapping,
)


def grayscale(frame: np.ndarray) -> np.ndarray:
    """BGR → single-channel gray; frames already gray pass through."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def to_hsv(frame: np.ndarray) -> np.ndarray:
    """BGR → HSV."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def gaussian_blur(frame: np.ndarray, ksize: int) -> np.ndarray:
    """Square Gaussian blur with auto sigma — kills sensor noise and
    sub-pixel wobble before differencing. Callers pass their tuned
    kernel size; there is no shared default on purpose."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def resize_to_max_edge(frame: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscale so the long edge is at most ``max_edge`` (aspect kept,
    INTER_AREA); smaller frames pass through untouched."""
    if max_edge <= 0:
        raise ValueError("max_edge must be positive")
    long_edge = max(frame.shape[:2])
    if long_edge <= max_edge:
        return frame
    new_size = (
        max(1, frame.shape[1] * max_edge // long_edge),
        max(1, frame.shape[0] * max_edge // long_edge),
    )
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    """Downscale so the width is at most ``width`` (aspect kept,
    INTER_AREA); narrower frames pass through untouched — upscaling
    would interpolation-smooth genuinely sharp pixels into false blur."""
    if width <= 0:
        raise ValueError("width must be positive")
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(
        frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA
    )


def phone_screen_crop_box(
    frame: np.ndarray, transforms
) -> tuple[int, int, int, int] | None:
    """Camera pixel rectangle (left, top, right, bottom) enclosing the phone screen.

    Uses the live frame dimensions. Returns None if calibration is missing
    or the rectangle degenerates after clamping. A changed camera aspect
    raises ValueError because the calibrated coordinates no longer apply.
    """
    if transforms is None:
        return None
    h, w = frame.shape[:2]
    (x0, y0), (x1, y1) = transforms.bbox_to_pixel_rect(
        [0.0, 0.0, 1.0, 1.0], frame_size=(w, h)
    )
    left, right = max(0, min(x0, x1)), min(w, max(x0, x1))
    top, bottom = max(0, min(y0, y1)), min(h, max(y0, y1))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def crop_to_phone_screen(
    frame: np.ndarray, transforms, max_long_edge: int | None = None
) -> np.ndarray:
    """Crop to the phone-screen region and downscale to cap vision tokens.

    ``max_long_edge`` defaults to ``CONFIG.compact.max_image_edge_px`` —
    the single knob for how large an image the LLM sees. Higher-resolution
    captures (2K/4K cameras) still land on the same edge; the extra source
    pixels survive as sharpness through the INTER_AREA downscale, not as
    payload.

    Returns the frame untouched if calibration is missing. Raises ValueError
    if the camera aspect changed or the calibrated screen misses the frame.
    """
    if max_long_edge is None:
        max_long_edge = CONFIG.compact.max_image_edge_px
    if transforms is None:
        return frame
    box = phone_screen_crop_box(frame, transforms)
    if box is None:
        raise ValueError("Calibrated phone screen does not overlap the camera frame")
    left, top, right, bottom = box
    return resize_to_max_edge(frame[top:bottom, left:right], max_long_edge)


def rectify_phone_screen(
    frame: np.ndarray,
    pct_to_cam: np.ndarray,
    camera_size: tuple[int, int],
    screen_size: tuple[int, int] | None,
    *,
    max_width: int | None = None,
) -> np.ndarray:
    """Warp the calibrated screen to an upright image with normalized tap coordinates.

    The camera mapping is normalized, so a same-aspect capture can use a
    different resolution. When the screenshot size is unknown, estimate
    its aspect ratio from the projected screen edges.
    Views use the configured long-edge cap. A width-calibrated consumer
    such as the badge detector can supply its own working width instead.
    """
    h, w = frame.shape[:2]
    if min(w, h, *camera_size) <= 0 or (
        screen_size is not None and min(screen_size) <= 0
    ):
        raise ValueError("Camera and screen dimensions must be positive")
    require_same_camera_aspect(camera_size, (w, h))
    validate_screen_mapping(pct_to_cam)

    # Average opposite edges so a foreshortened side cannot dictate the
    # resolution. A homography's raw columns are not pixel displacements.
    corners = screen_corners(pct_to_cam).T * (w, h)
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    native_w, native_h = (edges[:2] + edges[2:]) / 2
    screen_w, screen_h = screen_size or (native_w, native_h)
    scale = min(native_w / screen_w, native_h / screen_h)
    out_w = max(1, round(screen_w * scale))
    out_h = max(1, round(screen_h * scale))
    # WARP_INVERSE_MAP takes destination pixels to source pixels. Dividing
    # by the output size matches the x / width, y / height bbox convention.
    matrix = pct_to_cam.astype(np.float64, copy=True)
    # Projectively equivalent scales must produce the same pixels. The
    # screen horizon check guarantees nonzero depth at the origin.
    matrix /= matrix[2, 2]
    matrix[:2] *= [[w], [h]]
    matrix[:, :2] /= (out_w, out_h)
    screen = cv2.warpPerspective(
        frame,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if max_width is not None:
        return resize_to_width(screen, max_width)
    return resize_to_max_edge(screen, CONFIG.compact.max_image_edge_px)
