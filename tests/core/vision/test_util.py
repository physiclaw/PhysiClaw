"""Image codecs, bounding boxes and phone framing diagnostics."""

from __future__ import annotations

import logging
from types import MappingProxyType

import cv2
import numpy as np
import pytest

from physiclaw.common.image import read_image
from physiclaw.core.vision import util
from physiclaw.core.vision.util import (
    check_phone_in_frame,
    compact_json,
    decode_image,
    encode_jpeg,
)


def _solid_square(color_bgr: tuple[int, int, int], size: int = 200) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    return img


def _draw_rect(
    img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color_bgr: tuple[int, int, int]
) -> None:
    img[y1:y2, x1:x2] = color_bgr


def test_util_preserves_keypad_imports() -> None:
    from physiclaw.core.vision import keypad

    assert util.find_numpad_digit is keypad.find_numpad_digit
    assert util.NUMPAD_MIN_DIGITS == keypad.NUMPAD_MIN_DIGITS


def test_compact_json_empty_list() -> None:
    assert compact_json([]) == "[\n\n]\n"


def test_compact_json_single_item_indented_with_two_spaces() -> None:
    out = compact_json([{"a": 1}])

    assert out == '[\n  {"a": 1}\n]\n'


def test_compact_json_accepts_nested_read_only_mappings() -> None:
    row = MappingProxyType({"point": MappingProxyType({"x": 1})})

    assert compact_json(iter([row])) == '[\n  {"point": {"x": 1}}\n]\n'


def test_compact_json_multiple_items_separated_by_comma_and_newline() -> None:
    out = compact_json([{"a": 1}, {"b": 2}])

    assert out == '[\n  {"a": 1},\n  {"b": 2}\n]\n'


def test_compact_json_uses_ensure_ascii_false_for_non_ascii() -> None:
    out = compact_json([{"text": "你好"}])

    assert "你好" in out
    assert "\\u4f60" not in out  # not escape-encoded


# ---------- encode_jpeg / decode_image ----------


def test_encode_jpeg_then_decode_image_round_trips_to_close_pixel_values() -> None:
    img = _solid_square((100, 150, 200), size=64)

    blob = encode_jpeg(img)
    recovered = decode_image(blob)

    assert recovered.shape == img.shape
    # JPEG is lossy — allow ±5 per channel.
    assert np.allclose(recovered, img, atol=5)


def test_decode_image_raises_on_invalid_bytes() -> None:
    with pytest.raises(RuntimeError, match=r"^Failed to decode image bytes$"):
        decode_image(b"not an image")


def test_rotation_diagnostic_writes_unicode_path_and_survives_write_failure(
    tmp_path, monkeypatch, caplog
):
    path = tmp_path / "旋转 🚀.jpg"
    monkeypatch.setattr(util, "_ROTATION_DEBUG_PATH", str(path))
    frame = _phone_like_frame(800, 600, phone_w=600, phone_h=300)
    result = check_phone_in_frame(frame)
    assert result["ok"]
    assert read_image(path) is not None

    monkeypatch.setattr(
        util, "_ROTATION_DEBUG_PATH", str(tmp_path / "missing" / "frame.jpg")
    )
    assert check_phone_in_frame(frame) == result
    assert "Could not save camera rotation diagnostic" in caplog.text


# ---------- check_phone_in_frame ----------


def _phone_like_frame(
    img_w: int,
    img_h: int,
    phone_w: int,
    phone_h: int,
    cx: int | None = None,
    cy: int | None = None,
) -> np.ndarray:
    img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    if cx is None:
        cx = img_w // 2
    if cy is None:
        cy = img_h // 2
    _draw_rect(
        img,
        cx - phone_w // 2,
        cy - phone_h // 2,
        cx + phone_w // 2,
        cy + phone_h // 2,
        (255, 255, 255),
    )
    return img


def test_check_phone_in_frame_raises_when_no_bright_region(mocker) -> None:
    mocker.patch.object(util, "write_image")
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    with pytest.raises(RuntimeError, match=r"^No bright region in camera frame"):
        check_phone_in_frame(img)


def test_check_phone_in_frame_reports_ok_for_well_aligned_phone(mocker) -> None:
    mocker.patch.object(util, "write_image")
    # Aligned 2:1 phone covering roughly 37% of the frame.
    img = _phone_like_frame(800, 600, phone_w=600, phone_h=300)

    result = check_phone_in_frame(img)

    assert result["ok"] is True
    assert result["aspect_ratio"] == 2.0
    assert result["coverage"] >= 0.30


@pytest.mark.parametrize(
    "img_w,img_h,phone_w,phone_h",
    [
        (800, 600, 200, 100),
        (3840, 2160, 2038, 948),  # Real rig: ~23%, with a 1.9 MP phone region.
    ],
)
def test_check_phone_in_frame_returns_low_coverage_advice_without_warning_logs(
    mocker, caplog, img_w, img_h, phone_w, phone_h
) -> None:
    mocker.patch.object(util, "write_image")
    img = _phone_like_frame(img_w, img_h, phone_w=phone_w, phone_h=phone_h)

    with caplog.at_level(logging.INFO):
        result = check_phone_in_frame(img)

    assert result["ok"] is False
    assert len(result["issues"]) == 1
    assert "Move camera closer" in result["issues"][0]
    assert result["coverage"] == pytest.approx(
        phone_w * phone_h / (img_w * img_h), abs=0.01
    )
    assert result["issues"][0] in caplog.text
    assert all(record.levelno < logging.WARNING for record in caplog.records)


def test_check_phone_in_frame_accepts_coverage_just_above_25pct(mocker) -> None:
    mocker.patch.object(util, "write_image")
    img = _phone_like_frame(800, 600, phone_w=510, phone_h=255)

    result = check_phone_in_frame(img)

    assert result["coverage"] == 0.27
    assert not any("Move camera closer" in s for s in result["issues"])


def test_check_phone_in_frame_flags_misaligned_long_axis(mocker) -> None:
    mocker.patch.object(util, "write_image")
    # Image landscape but phone portrait.
    img = _phone_like_frame(800, 600, phone_w=200, phone_h=600)

    result = check_phone_in_frame(img)

    assert any("long axes not aligned" in s for s in result["issues"])


def test_check_phone_in_frame_flags_rotated_phone(mocker) -> None:
    mocker.patch.object(util, "write_image")
    # Build a phone tilted ~10° — drawn via a rotation transform.
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    src_corners = np.array(
        [[200, 150], [600, 150], [600, 450], [200, 450]], dtype=np.float32
    )
    cx, cy = 400, 300
    M = cv2.getRotationMatrix2D((cx, cy), 10, 1.0)
    rotated = cv2.transform(src_corners.reshape(-1, 1, 2), M).reshape(-1, 2)
    cv2.fillPoly(img, [rotated.astype(np.int32)], (255, 255, 255))

    result = check_phone_in_frame(img)

    assert any("Straighten camera" in s for s in result["issues"])


def test_check_phone_in_frame_flags_aspect_ratio_outside_2to1_tolerance(
    mocker,
) -> None:
    mocker.patch.object(util, "write_image")
    # A square (1:1) phone — aspect 1.0, far from 2.0.
    img = _phone_like_frame(800, 600, phone_w=400, phone_h=400)

    result = check_phone_in_frame(img)

    assert any("Camera may be tilted" in s for s in result["issues"])


def test_encode_view_jpeg_caps_long_edge_at_compact_config(monkeypatch) -> None:
    from physiclaw.common.config import CONFIG
    from physiclaw.core.vision.util import decode_image, encode_view_jpeg

    monkeypatch.setattr(CONFIG.compact, "max_image_edge_px", 100)
    img = np.full((300, 600, 3), 128, dtype=np.uint8)

    out = decode_image(encode_view_jpeg(img))

    assert max(out.shape[:2]) == 100


def test_encode_view_jpeg_leaves_small_frames_at_native_size() -> None:
    from physiclaw.core.vision.util import decode_image, encode_view_jpeg

    img = np.full((300, 200, 3), 128, dtype=np.uint8)

    out = decode_image(encode_view_jpeg(img))

    assert out.shape == (300, 200, 3)
