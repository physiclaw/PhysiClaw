"""Encode and decode images, normalize pixel boxes and check phone framing.

Box validation lives in ``physiclaw.common.bbox`` and keypad detection in
``physiclaw.core.vision.keypad``. Their earlier imports still work here.
"""

import json
import logging
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np

from physiclaw.common.bbox import bbox_on_screen as bbox_on_screen
from physiclaw.common.bbox import validate_bbox as validate_bbox
from physiclaw.common.config import CONFIG
from physiclaw.common.image import checked_image_size, write_image
from physiclaw.common.text import json_mapping_default
from physiclaw.core.vision.keypad import NUMPAD_MIN_DIGITS as NUMPAD_MIN_DIGITS
from physiclaw.core.vision.keypad import find_numpad_digit as find_numpad_digit
from physiclaw.core.vision.preprocess import grayscale, resize_to_max_edge

log = logging.getLogger(__name__)

_ROTATION_DEBUG_PATH = str(
    Path(tempfile.gettempdir()) / "physiclaw_camera_rotation.jpg"
)


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    """Encode a BGR frame to JPEG bytes."""
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok or not jpeg.size:
        raise RuntimeError("Failed to encode JPEG")
    return jpeg.tobytes()


def encode_view_jpeg(frame: np.ndarray) -> bytes:
    """Encode a view as JPEG, limiting its longest edge to the configured pixel cap."""
    return encode_jpeg(resize_to_max_edge(frame, CONFIG.compact.max_image_edge_px))


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes (PNG or JPEG) to a BGR frame. Raises on failure."""
    if checked_image_size(data) is None:
        raise RuntimeError("Failed to decode image bytes")
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Failed to decode image bytes")
    return frame


class FrameCheck(TypedDict):
    ok: bool
    issues: list[str]
    phone_region: list[int]
    image_size: list[int]
    aspect_ratio: float
    coverage: float


def check_phone_in_frame(frame: np.ndarray) -> FrameCheck:
    """Measure phone coverage, shape and alignment in one overhead frame.

    Return the measurements and any setup issues. Raise RuntimeError if no
    bright region is visible. When available, the annotated diagnostic image
    is named ``physiclaw_camera_rotation.jpg`` in the temporary directory.
    """
    gray = grayscale(frame)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No bright region in camera frame — is the phone on?")

    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    rect_w, rect_h = rect[1]
    phone_area_px = rect_w * rect_h
    img_h, img_w = frame.shape[:2]
    coverage = phone_area_px / (img_w * img_h)
    bx, by, bw, bh = cv2.boundingRect(largest)
    issues: list[str] = []

    annotated = frame.copy()
    cv2.drawContours(annotated, [largest], -1, (0, 255, 0), 3)
    cv2.drawContours(
        annotated, [cv2.boxPoints(rect).astype(np.int32)], -1, (0, 200, 255), 2
    )
    cv2.putText(
        annotated,
        f"area {coverage:.0%}",
        (bx + 5, by + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    try:
        write_image(_ROTATION_DEBUG_PATH, annotated)
    except (OSError, cv2.error):
        log.warning("Could not save camera rotation diagnostic", exc_info=True)

    # Phone edges should be parallel to image edges (< 3° deviation).
    pts = cv2.boxPoints(rect)
    edges = [(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    longest_edge = max(edges, key=lambda e: np.linalg.norm(e[1] - e[0]))
    angle_deg = abs(
        np.degrees(
            np.arctan2(
                longest_edge[1][1] - longest_edge[0][1],
                longest_edge[1][0] - longest_edge[0][0],
            )
        )
    )
    rotation_dev = min(angle_deg % 90, 90 - angle_deg % 90)
    if rotation_dev >= 3.0:
        issues.append(
            f"Straighten camera — phone edges rotated {rotation_dev:.1f}° from image"
        )

    # Long axes aligned (phone long axis parallel to image long axis).
    if (bw > bh) != (img_w > img_h):
        issues.append("Rotate camera 90° — long axes not aligned")

    # Aspect ratio sanity check (camera tilt).
    phone_long = max(rect_w, rect_h)
    phone_short = min(rect_w, rect_h)
    phone_ratio = phone_long / max(phone_short, 1)
    ratio_diff = abs(phone_ratio - 2.0) / 2.0
    if ratio_diff >= 0.15:
        issues.append(
            f"Camera may be tilted — phone aspect {phone_ratio:.2f} (diff {ratio_diff:.0%})"
        )

    # Coverage is setup advice, not a runtime image-quality failure: a 4K
    # frame can retain ample screen detail below this framing target.
    if coverage < 0.25:
        issues.append(
            f"Move camera closer — phone covers only {coverage:.0%} of image (need ≥25%)"
        )

    log.info(
        f"  Phone in frame: {rect_w:.0f}×{rect_h:.0f}px, "
        f"edge dev {rotation_dev:.1f}°, aspect {phone_ratio:.2f}, coverage {coverage:.0%}"
    )
    if issues:
        log.info(f"  Camera setup issues: {'; '.join(issues)}")

    return {
        "ok": not issues,
        "issues": issues,
        "phone_region": [round(rect_w), round(rect_h)],
        "image_size": [img_w, img_h],
        "aspect_ratio": round(phone_ratio, 2),
        "coverage": round(coverage, 2),
    }


def normalized_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> list[float]:
    """Express a pixel box as fractions of the image it was detected in."""
    left, top, right, bottom = bbox
    return [left / width, top / height, right / width, bottom / height]


def compact_json(items: Iterable[Mapping[str, object]]) -> str:
    """Pretty-print mappings as a JSON array with one item per line."""
    lines = (
        "  " + json.dumps(item, ensure_ascii=False, default=json_mapping_default)
        for item in items
    )
    return "[\n" + ",\n".join(lines) + "\n]\n"
