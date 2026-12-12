"""Read and write diagnostic images and limit the size of images sent to models."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from physiclaw.common import config

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)

_JPEG_MAGIC = b"\xff\xd8\xff"  # JPEG SOI marker
# Allow an 8K frame, while bounding a decoded BGR buffer to 96 MiB.
MAX_IMAGE_PIXELS = 32 * 1024 * 1024
MAX_IMAGE_DIMENSION = 16_384


def read_image(path: str | Path) -> np.ndarray | None:
    """Return a color image in OpenCV's BGR order, or None if the file cannot be read
    or decoded.
    """
    import cv2
    import numpy as np

    try:
        data = Path(path).read_bytes()
        if data:
            return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        pass
    return None


def write_image(path: str | Path, frame: np.ndarray) -> None:
    """Write an encoded image through Python's Unicode-capable filesystem I/O."""
    import cv2

    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, frame)
    if not ok:
        raise OSError(f"Could not encode image: {path}")
    path.write_bytes(memoryview(encoded))


class ImageSizeError(ValueError):
    """Image dimensions exceed the application's allocation budget."""


def _require_image_size(width: int, height: int) -> None:
    if (
        width > MAX_IMAGE_DIMENSION
        or height > MAX_IMAGE_DIMENSION
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise ImageSizeError(
            f"image dimensions {width}x{height} exceed the decode limit "
            f"({MAX_IMAGE_PIXELS} pixels, {MAX_IMAGE_DIMENSION} per dimension)"
        )


def _webp_header_size(raw: bytes) -> tuple[int, int] | None:
    # Pillow 13's WebP open allocates its animation canvas before returning
    # .size. Use its own header reader first, isolated here because it is a
    # private API within our pinned pillow>=13,<14 dependency. An unavailable
    # helper or unreadable header must never fall through to the decoder.
    from PIL import WebPImagePlugin

    reader = getattr(WebPImagePlugin, "_get_size", None)
    return reader(raw[:30]) if reader is not None else None


def checked_image_size(raw: bytes) -> tuple[int, int] | None:
    """Read supported metadata before pixel allocation, enforcing a hard cap.

    None means unsupported/corrupt metadata; callers keep their existing
    decode-failure policy. Oversized dimensions raise ImageSizeError and
    must never select a fallback that forwards or decodes the original.
    Restrict metadata probing to JPEG/PNG/WebP and leave Pillow's process-wide
    warning and decoder settings untouched.
    """
    from PIL import Image

    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        size = _webp_header_size(raw)
        if size is None:
            return None
        _require_image_size(*size)
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as encoded:
            size = encoded.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageSizeError("image dimensions exceed the decode limit") from exc
    except (OSError, ValueError, SyntaxError):
        return None
    _require_image_size(*size)
    return size


def image_media_type(raw: bytes) -> Literal["image/jpeg", "image/png"] | None:
    """Identify JPEG or PNG by signature without decoding the image."""
    if raw.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def image_dimensions(raw: bytes) -> tuple[int, int]:
    """Validate an encoded image and return its decoded width and height in pixels."""
    import cv2
    import numpy as np

    if checked_image_size(raw) is None:
        raise ValueError("invalid observation image")
    try:
        decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("invalid observation image") from exc
    if decoded is None:
        raise ValueError("invalid observation image")
    height, width = decoded.shape[:2]
    return width, height


def scale_image_bytes(raw: bytes) -> tuple[bytes, str]:
    """Return image bytes and a MIME type for message history.

    Resize to fit the configured long-edge limit in pixels and encode as JPEG.
    A JPEG already within the limit is returned unchanged. Dimensions over the
    decode limit raise ImageSizeError. If the format is unrecognized or the
    codec fails, return the original bytes as application/octet-stream.
    """
    import cv2
    import numpy as np

    # A configuration edit can replace CONFIG between calls.
    max_edge = config.CONFIG.compact.max_image_edge_px
    quality = config.CONFIG.compact.jpeg_quality
    if checked_image_size(raw) is None:
        return raw, "application/octet-stream"
    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            log.info(
                "scale_image_bytes: decode failed on %d bytes",
                len(raw),
            )
            return raw, "application/octet-stream"
        h, w = img.shape[:2]
        long_edge = max(h, w)
        if long_edge <= max_edge and raw.startswith(_JPEG_MAGIC):
            return raw, "image/jpeg"
        if long_edge > max_edge:
            scale = max_edge / long_edge
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            log.info("scale_image_bytes: encode failed")
            return raw, "application/octet-stream"
        return buf.tobytes(), "image/jpeg"
    except cv2.error:
        log.info(
            "scale_image_bytes: OpenCV could not process image",
            exc_info=True,
        )
        return raw, "application/octet-stream"
