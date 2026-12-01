"""Tests for `physiclaw.core.vision.preprocess` — shared frame stages."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from physiclaw.core.vision.preprocess import (
    CONFIG,
    crop_to_phone_screen,
    gaussian_blur,
    grayscale,
    phone_screen_crop_box,
    rectify_phone_screen,
    resize_to_max_edge,
    resize_to_width,
    to_hsv,
)

# ---------- grayscale / to_hsv ----------


def test_grayscale_converts_bgr() -> None:
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)

    gray = grayscale(img)

    assert gray.ndim == 2
    # Red's ITU-R 601 luma weight is 0.299 → 76.
    assert int(gray[0, 0]) == 76


def test_grayscale_passes_through_already_gray() -> None:
    gray = np.full((4, 4), 128, dtype=np.uint8)

    assert grayscale(gray) is gray


def test_to_hsv_matches_cv2() -> None:
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[:, :] = (255, 0, 0)  # pure blue

    hsv = to_hsv(img)

    assert tuple(hsv[0, 0]) == (120, 255, 255)


# ---------- gaussian_blur ----------


def test_gaussian_blur_matches_cv2_square_kernel() -> None:
    rng = np.random.default_rng(3)
    gray = rng.integers(0, 255, size=(32, 32), dtype=np.uint8)

    # OpenCV 4.13 races when splitting a small image across many workers
    # (opencv/opencv#28370). Check exact pixels, even on low-core CI hosts.
    previous_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        expected = cv2.GaussianBlur(gray, (5, 5), 0)
        cv2.setNumThreads(32)
        for _ in range(100):
            np.testing.assert_array_equal(gaussian_blur(gray, 5), expected)
    finally:
        cv2.setNumThreads(previous_threads)


# ---------- resize_to_max_edge ----------


def test_resize_to_max_edge_downscales_keeping_aspect() -> None:
    frame = np.zeros((2000, 1000, 3), dtype=np.uint8)

    out = resize_to_max_edge(frame, 1024)

    assert out.shape == (1024, 512, 3)


def test_resize_to_max_edge_passes_through_small_frames() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert resize_to_max_edge(frame, 1024) is frame


def test_resize_to_max_edge_truncates_short_edge() -> None:
    # Short edge scales by int() truncation — pinned so a rounding change
    # (which would shift every downstream pixel measurement) is caught.
    frame = np.zeros((1001, 3000, 3), dtype=np.uint8)

    out = resize_to_max_edge(frame, 1024)

    assert out.shape == (int(1001 * 1024 / 3000), 1024, 3)


# ---------- resize_to_width ----------


def test_resize_to_width_downscales_wide_frames() -> None:
    frame = np.zeros((100, 960), dtype=np.uint8)

    out = resize_to_width(frame, 480)

    assert out.shape == (50, 480)


def test_resize_to_width_never_upscales() -> None:
    # Upscaling would interpolation-smooth sharp pixels into false blur.
    frame = np.zeros((100, 200), dtype=np.uint8)

    assert resize_to_width(frame, 480) is frame


def test_resize_to_width_rounds_height() -> None:
    # Height scales by round() (not truncation) — pinned like the
    # max-edge test above; sharpness thresholds depend on it.
    frame = np.zeros((101, 960), dtype=np.uint8)

    out = resize_to_width(frame, 480)

    assert out.shape == (round(101 * 480 / 960), 480)


# ---------- phone_screen_crop_box ----------


def test_phone_screen_crop_box_returns_none_when_transforms_missing() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert phone_screen_crop_box(frame, None) is None


def test_phone_screen_crop_box_returns_clamped_box_for_in_bounds_rect() -> None:
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((100, 80), (700, 520)))

    out = phone_screen_crop_box(frame, transforms)

    assert out == (100, 80, 700, 520)


def test_phone_screen_crop_box_clamps_box_to_frame_bounds() -> None:
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    # tl beyond top-left, br beyond bottom-right.
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((-50, -30), (900, 700)))

    out = phone_screen_crop_box(frame, transforms)

    assert out == (0, 0, 800, 600)


def test_phone_screen_crop_box_returns_none_for_degenerate_rect() -> None:
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    # Both corners at the same point — zero area after clamping.
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((100, 100), (100, 100)))

    assert phone_screen_crop_box(frame, transforms) is None


def test_phone_screen_crop_box_handles_inverted_corners() -> None:
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    # Coords swapped: br listed first conceptually.
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((700, 520), (100, 80)))

    out = phone_screen_crop_box(frame, transforms)

    assert out == (100, 80, 700, 520)


# ---------- crop_to_phone_screen ----------


def test_crop_to_phone_screen_returns_frame_unchanged_when_transforms_none() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    out = crop_to_phone_screen(frame, transforms=None)

    assert out is frame


def test_crop_to_phone_screen_returns_cropped_region_when_box_fits() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((100, 80), (300, 200)))

    out = crop_to_phone_screen(frame, transforms, max_long_edge=1024)

    assert out.shape == (120, 200, 3)  # (h, w, c) — cropped to box size


def test_crop_to_phone_screen_downscales_when_long_edge_exceeds_cap() -> None:
    frame = np.zeros((900, 700, 3), dtype=np.uint8)
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((0, 0), (700, 900)))

    out = crop_to_phone_screen(frame, transforms, max_long_edge=400)

    # Long edge 900 → 400; short edge 700 → int(700 * 400/900) = 311.
    assert max(out.shape[:2]) == 400
    assert out.shape == (400, 311, 3)


def test_crop_to_phone_screen_default_cap_reads_compact_config(monkeypatch) -> None:
    # No explicit max_long_edge → the single [compact] max_image_edge_px
    # knob decides how large a view the LLM sees.
    monkeypatch.setattr(CONFIG.compact, "max_image_edge_px", 400)
    frame = np.zeros((900, 700, 3), dtype=np.uint8)
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((0, 0), (700, 900)))

    out = crop_to_phone_screen(frame, transforms)

    assert max(out.shape[:2]) == 400


@example(h=1, w=841, cap=2)
@given(h=st.integers(1, 30), w=st.integers(31, 1000), cap=st.integers(1, 30))
def test_resize_to_max_edge_preserves_nonempty_pixels(h, w, cap):
    frame = np.full((h, w, 3), 127, dtype=np.uint8)

    out = resize_to_max_edge(frame, cap)

    assert 1 <= out.shape[0] <= cap
    assert out.shape[1] == cap
    assert np.all(out == 127)


@example(h=1, w=841, cap=2)
@given(h=st.integers(1, 30), w=st.integers(31, 1000), cap=st.integers(1, 30))
def test_resize_to_width_preserves_nonempty_pixels(h, w, cap):
    frame = np.full((h, w, 3), 127, dtype=np.uint8)

    out = resize_to_width(frame, cap)

    assert 1 <= out.shape[0] <= h
    assert out.shape[1] == cap
    assert np.all(out == 127)


def test_crop_to_phone_screen_off_frame_calibration_rejects_desk_pixels():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    transforms = SimpleNamespace(bbox_to_pixel_rect=lambda b: ((200, 200), (300, 300)))

    with pytest.raises(ValueError, match="screen.*outside|screen.*overlap"):
        crop_to_phone_screen(frame, transforms)


@pytest.mark.parametrize(
    ("mapping", "camera_size", "message"),
    [
        ([[1, 0, 0.1], [0, 1, 0]], (80, 160), "outside"),
        ([[0, 0, 0], [0, 1, 0]], (80, 160), "invertible"),
        ([[1, 0, 0], [0, 1, 0]], (160, 80), "aspect"),
    ],
)
def test_rectified_view_rejects_unusable_calibration(mapping, camera_size, message):
    frame = np.zeros((160, 80, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=message):
        rectify_phone_screen(frame, np.array(mapping), camera_size, (80, 160))


def test_rectified_view_preserves_upright_pixels_after_same_aspect_mode_change():
    camera = np.arange(160 * 80, dtype=np.uint8).reshape((160, 80))
    mapping = np.array([[0.5, 0, 0.25], [0, 0.5, 0.25]])
    view = rectify_phone_screen(camera, mapping, (40, 80), screen_size=None)
    np.testing.assert_array_equal(view, camera[40:120, 20:60])


@given(degrees=st.integers(-180, 180))
def test_rectified_pixels_sample_the_calibrated_camera_point_at_any_rotation(degrees):
    # A pixel carries its own camera (x, y), so its value identifies the
    # source of the sample without using another image warp as the oracle.
    w, h = 128, 144
    camera = np.dstack(np.meshgrid(np.arange(w), np.arange(h))).astype(np.float32)
    angle = np.deg2rad(degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    axes = np.array([[cos, -sin], [sin, cos]]) @ np.diag([36, 80])
    origin = np.array([w, h]) / 2 - axes @ [0.5, 0.5]
    mapping = np.column_stack([axes, origin]) / np.array([[w], [h]])

    view = rectify_phone_screen(camera, mapping, (w, h), (36, 80))

    y, x = np.indices(view.shape[:2])
    expected = origin + np.stack([x / 36, y / 80], axis=-1) @ axes.T
    np.testing.assert_allclose(view, expected, atol=0.04)


@pytest.mark.parametrize("camera,screen", [((0, 0), None), ((80, 160), (0, 160))])
def test_rectified_view_rejects_zero_calibration_dimensions(camera, screen):
    frame = np.zeros((160, 80), dtype=np.uint8)
    with pytest.raises(ValueError, match="dimensions must be positive"):
        rectify_phone_screen(frame, np.eye(2, 3), camera, screen)


@pytest.mark.parametrize("limit", [0, -1])
@pytest.mark.parametrize("resize", [resize_to_max_edge, resize_to_width])
def test_resize_nonpositive_limit_raises(resize, limit):
    frame = np.zeros((10, 20, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="must be positive"):
        resize(frame, limit)
