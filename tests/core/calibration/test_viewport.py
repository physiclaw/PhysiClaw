"""Tests for `physiclaw.core.calibration.viewport` — pre-cal mapping.

Covers the full
`measure_viewport_shift` step driven by synthetic screenshots: cache
hit, pending-upload fast path, fresh-wait fallback, and every
RuntimeError branch (missing dimension, timeout, decode failure, no
orange square).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from physiclaw.core.bridge import BridgeState
from physiclaw.core.calibration import viewport as viewport_mod
from physiclaw.core.calibration.transforms import ViewportShift
from physiclaw.core.calibration.viewport import measure_viewport_shift


@pytest.fixture(autouse=True)
def _cache_dir(mocker, tmp_path):
    mocker.patch.object(
        viewport_mod.paths, "calibration_cache_dir", return_value=tmp_path
    )


def _phone_dimension():
    return {"width": 390, "height": 844, "viewport_width": 390, "viewport_height": 760}


def _orange_square_image(
    *,
    css_size: int = 50,
    dpr: float = 3.0,
    expected_cx: int = 125,
    expected_cy: int = 225,
    actual_cx: int | None = None,
    actual_cy: int | None = None,
    sw: int = 1170,
    sh: int = 2532,
    encoding: str = ".jpg",
) -> bytes:
    """Build a JPEG with an orange square at a known position."""
    img = np.zeros((sh, sw, 3), dtype=np.uint8)
    px_size = int(css_size * dpr)
    cx = actual_cx if actual_cx is not None else int(expected_cx * dpr)
    cy = actual_cy if actual_cy is not None else int(expected_cy * dpr)
    half = px_size // 2
    # OpenCV BGR — orange is roughly (0, 165, 255).
    img[cy - half : cy + half, cx - half : cx + half] = (0, 165, 255)
    ok, buf = cv2.imencode(encoding, img)
    assert ok
    return buf.tobytes()


def test_measure_viewport_shift_raises_when_dim_missing(mocker) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = None

    with pytest.raises(RuntimeError, match="Screen dimension not received"):
        measure_viewport_shift(cal, MagicMock())


@pytest.mark.parametrize(
    "key", ["width", "height", "viewport_width", "viewport_height"]
)
def test_measure_viewport_shift_requires_complete_dimensions(mocker, key) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    del cal.screen_dimension[key]

    with pytest.raises(RuntimeError, match="Screen dimension not received"):
        measure_viewport_shift(cal, MagicMock())


def test_measure_viewport_shift_raises_when_screenshot_timeout(
    mocker,
    tmp_path: Path,
    caplog,
) -> None:
    import logging

    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = None
    bridge.wait_screenshot.return_value = None
    bridge.connectivity_hint.return_value = None  # phone still polling

    def wait_screenshot(*args, **kwargs):
        # The instruction must be visible BEFORE the blocking wait.
        notices = [r for r in caplog.records if getattr(r, "console", False)]
        assert any("tap AssistiveTouch once" in r.console_message for r in notices)
        return None

    bridge.wait_screenshot.side_effect = wait_screenshot
    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError, match="Tap AssistiveTouch once"):
            measure_viewport_shift(cal, bridge, fresh=True)


def test_measure_viewport_shift_timeout_carries_connectivity_hint(
    mocker,
    tmp_path: Path,
) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = None
    bridge.wait_screenshot.return_value = None
    bridge.connectivity_hint.return_value = (
        "the phone may be off Wi-Fi or on a different Wi-Fi network than this computer"
    )

    with pytest.raises(RuntimeError, match="may be off Wi-Fi"):
        measure_viewport_shift(cal, bridge, fresh=True)


def test_measure_viewport_shift_raises_on_decode_failure(
    mocker,
    tmp_path: Path,
) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = None
    bridge.wait_screenshot.return_value = b"not an image"

    with pytest.raises(RuntimeError, match="Failed to decode"):
        measure_viewport_shift(cal, bridge, fresh=True)


def test_viewport_rejects_oversized_metadata_before_pixel_decode(
    monkeypatch, mocker, tmp_path
) -> None:
    from physiclaw.common import image

    ok, encoded = cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))
    assert ok
    monkeypatch.setattr(image, "MAX_IMAGE_PIXELS", 100)
    mocker.patch.object(viewport_mod.time, "sleep")
    decode = mocker.patch.object(
        cv2, "imdecode", side_effect=AssertionError("pixel decode")
    )
    cal, bridge = MagicMock(), MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge.take_pending_screenshot.return_value = None
    bridge.wait_screenshot.return_value = encoded.tobytes()

    with pytest.raises(image.ImageSizeError, match="decode limit"):
        measure_viewport_shift(cal, bridge, fresh=True)
    decode.assert_not_called()


@pytest.mark.parametrize("source", ["cache", "pending"])
def test_oversized_candidate_falls_back_to_a_fresh_screenshot(
    mocker, tmp_path, source
) -> None:
    from physiclaw.common.image import MAX_IMAGE_DIMENSION

    ok, encoded = cv2.imencode(
        ".png", np.zeros((1, MAX_IMAGE_DIMENSION + 1, 3), dtype=np.uint8)
    )
    assert ok
    oversized = encoded.tobytes()
    fresh = _orange_square_image()
    mocker.patch.object(viewport_mod.time, "sleep")
    if source == "cache":
        (tmp_path / "viewport.img").write_bytes(oversized)
    cal, bridge = MagicMock(), MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge.take_pending_screenshot.return_value = (
        oversized if source == "pending" else None
    )
    bridge.wait_screenshot.return_value = fresh
    decode = mocker.patch.object(cv2, "imdecode", wraps=cv2.imdecode)

    transform = measure_viewport_shift(cal, bridge, fresh=source == "pending")

    assert isinstance(transform, ViewportShift)
    bridge.clear_screenshot.assert_not_called()
    bridge.wait_screenshot.assert_called_once_with(
        timeout=30.0, received_after=cal.phase_since
    )
    decode.assert_called_once()
    assert decode.call_args.args[0].tobytes() == fresh
    assert (tmp_path / "viewport.img").read_bytes() == fresh


def test_measure_viewport_shift_raises_when_no_orange_detected(
    mocker,
    tmp_path: Path,
) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    # All-black image — no orange to find.
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = None
    bridge.wait_screenshot.return_value = buf.tobytes()

    with pytest.raises(RuntimeError, match="Could not detect orange square"):
        measure_viewport_shift(cal, bridge, fresh=True)


def test_measure_viewport_shift_succeeds_and_caches(
    mocker,
    tmp_path: Path,
) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = None
    bridge.wait_screenshot.return_value = _orange_square_image()

    transform = measure_viewport_shift(cal, bridge, fresh=True)

    assert isinstance(transform, ViewportShift)
    assert transform.dpr > 0
    assert cal.viewport_shift is transform
    # Cache was written.
    assert (tmp_path / "viewport.img").exists()
    bridge.wait_screenshot.assert_called_once_with(
        timeout=30.0, received_after=cal.phase_since
    )


def test_measure_viewport_shift_uses_pending_upload_without_waiting(
    mocker,
    tmp_path: Path,
) -> None:
    # Best-UX path: the user tapped while the square was showing,
    # before pressing Measure — that shot is used straight away.
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    cal.phase_since = 123.0
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = _orange_square_image()

    transform = measure_viewport_shift(cal, bridge, fresh=True)

    assert isinstance(transform, ViewportShift)
    bridge.take_pending_screenshot.assert_called_once_with(received_after=123.0)
    bridge.wait_screenshot.assert_not_called()
    bridge.clear_screenshot.assert_not_called()


def test_measure_viewport_shift_falls_back_when_pending_upload_unusable(
    mocker,
    tmp_path: Path,
) -> None:
    # A pending shot without the square (tapped mid-render) must not fail
    # the step — it falls back to waiting for a fresh upload.
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = b"not an image"
    bridge.wait_screenshot.return_value = _orange_square_image()

    transform = measure_viewport_shift(cal, bridge, fresh=True)

    assert isinstance(transform, ViewportShift)
    bridge.clear_screenshot.assert_not_called()
    bridge.wait_screenshot.assert_called_once_with(
        timeout=30.0, received_after=cal.phase_since
    )


def test_upload_in_flight_when_measure_starts_is_preserved(mocker, tmp_path):
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock(phase_since=0, screen_dimension=_phone_dimension())
    bridge = BridgeState()
    bridge.arm_upload()
    token = bridge.screenshot_upload_token()
    data = _orange_square_image()

    def pending_check(**kwargs):
        assert bridge.receive_screenshot(data, upload_token=token)
        return None  # check raced the upload completing

    mocker.patch.object(bridge, "take_pending_screenshot", side_effect=pending_check)
    mocker.patch.object(
        bridge._screenshot_ready,
        "wait",
        side_effect=AssertionError("lost pending upload"),
    )
    assert measure_viewport_shift(cal, bridge, fresh=True).screenshot_width == 1170


def test_viewport_detects_square_among_other_orange_shapes():
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    image[10:110, 160:290] = (0, 165, 255)
    cv2.circle(image, (80, 70), 65, (0, 165, 255), -1)
    image[150:200, 100:150] = (0, 165, 255)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    _, rect = viewport_mod._decode_screenshot_square(encoded.tobytes())
    assert rect == (100, 150, 50, 50)


def test_measure_viewport_shift_uses_cache_when_not_fresh(
    mocker,
    tmp_path: Path,
) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    (tmp_path / "viewport.img").write_bytes(_orange_square_image())
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = None

    transform = measure_viewport_shift(cal, bridge, fresh=False)

    assert isinstance(transform, ViewportShift)
    # Cache hit path → bridge.wait_screenshot never called.
    bridge.wait_screenshot.assert_not_called()


def test_measure_viewport_shift_caches_png_without_reencoding(
    mocker,
    tmp_path: Path,
) -> None:
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock()
    cal.screen_dimension = _phone_dimension()
    bridge = MagicMock()
    # No pending upload → falls through to the fresh wait_screenshot path.
    bridge.take_pending_screenshot.return_value = None
    data = _orange_square_image(encoding=".png")
    bridge.wait_screenshot.return_value = data

    measure_viewport_shift(cal, bridge, fresh=True)

    assert (tmp_path / "viewport.img").read_bytes() == data


def _viewport_upload(mocker, tmp_path, data):
    mocker.patch.object(viewport_mod.time, "sleep")
    cal = MagicMock(screen_dimension=_phone_dimension())
    bridge = MagicMock()
    bridge.take_pending_screenshot.return_value = data
    return cal, bridge


def test_fresh_jpeg_replaces_cached_png(mocker, tmp_path) -> None:
    (tmp_path / "viewport.img").write_bytes(_orange_square_image(encoding=".png"))
    data = _orange_square_image(actual_cy=775)
    cal, bridge = _viewport_upload(mocker, tmp_path, data)
    fresh = measure_viewport_shift(cal, bridge, fresh=True)

    bridge.take_pending_screenshot.return_value = None
    cached = measure_viewport_shift(cal, bridge)

    assert fresh.offset_y > 50
    assert cached == fresh
    assert (tmp_path / "viewport.img").read_bytes() == data
    bridge.wait_screenshot.assert_not_called()


@pytest.mark.parametrize("bad_data", [b"", b"not an image"])
def test_measure_viewport_shift_replaces_corrupt_cache_from_upload(
    mocker, tmp_path, bad_data
) -> None:
    cache = tmp_path / "viewport.img"
    cache.write_bytes(bad_data)
    data = _orange_square_image()
    cal, bridge = _viewport_upload(mocker, tmp_path, None)
    bridge.wait_screenshot.return_value = data

    transform = measure_viewport_shift(cal, bridge)

    assert cal.viewport_shift is transform
    assert cache.read_bytes() == data
    bridge.wait_screenshot.assert_called_once()


def test_measure_viewport_shift_uses_upload_when_cache_read_fails(
    mocker, tmp_path
) -> None:
    (tmp_path / "viewport.img").write_bytes(b"unreadable")
    cal, bridge = _viewport_upload(mocker, tmp_path, None)
    bridge.wait_screenshot.return_value = _orange_square_image()
    mocker.patch.object(Path, "read_bytes", side_effect=OSError("read failed"))

    transform = measure_viewport_shift(cal, bridge)

    assert cal.viewport_shift is transform
    bridge.wait_screenshot.assert_called_once()


def test_pending_upload_updates_offset_even_when_the_cache_matches_the_device(
    mocker, tmp_path
):
    cache = tmp_path / "viewport.img"
    cache.write_bytes(_orange_square_image(encoding=".png"))
    data = _orange_square_image(actual_cy=775, encoding=".png")
    cal, bridge = _viewport_upload(mocker, tmp_path, data)
    cal.screen_dimension.update(width=390, height=844, viewport_height=760)

    transform = measure_viewport_shift(cal, bridge)

    assert transform.offset_y == 100
    assert cache.read_bytes() == data
    bridge.wait_screenshot.assert_not_called()


@pytest.mark.parametrize(
    "wrong_size",
    [(1170, 2532, 3), (1334, 750, 2)],
    ids=["other-device", "other-orientation"],
)
def test_mismatched_cached_geometry_remeasures_current_phone(
    mocker, tmp_path, wrong_size
):
    cache = tmp_path / "viewport.img"
    w, h, scale = wrong_size
    cache.write_bytes(_orange_square_image(sw=w, sh=h, dpr=scale, encoding=".png"))
    current = _orange_square_image(sw=750, sh=1334, dpr=2, encoding=".png")
    cal, bridge = _viewport_upload(mocker, tmp_path, None)
    cal.screen_dimension.update(
        width=375, height=667, viewport_width=375, viewport_height=600
    )
    bridge.wait_screenshot.return_value = current

    transform = measure_viewport_shift(cal, bridge)

    assert transform.css_to_pct(300, 400) == pytest.approx((0.8, 800 / 1334))
    assert cache.read_bytes() == current
    bridge.wait_screenshot.assert_called_once()


def test_resized_landscape_cache_matches_natural_orientation_report(mocker, tmp_path):
    # The browser reports portrait screen dimensions. The current window and
    # screenshot are landscape, and the upload is half native Retina size.
    data = _orange_square_image(sw=667, sh=375, dpr=1, encoding=".png")
    (tmp_path / "viewport.img").write_bytes(data)
    cal, bridge = _viewport_upload(mocker, tmp_path, None)
    cal.screen_dimension.update(
        width=375, height=667, viewport_width=667, viewport_height=320
    )

    transform = measure_viewport_shift(cal, bridge)

    assert transform == ViewportShift(0, 0, 1, 667, 375)
    bridge.wait_screenshot.assert_not_called()


@pytest.mark.parametrize("pending", [True, False])
@pytest.mark.parametrize(
    "bad_square",
    [{"sw": 750, "sh": 1334, "dpr": 2}, {"actual_cx": 820}],
    ids=["other-device", "offscreen-viewport"],
)
def test_unusable_upload_cannot_replace_a_matching_cache(
    mocker, tmp_path, pending, bad_square
):
    cached = _orange_square_image(encoding=".png")
    cache = tmp_path / "viewport.img"
    cache.write_bytes(cached)
    wrong = _orange_square_image(**bad_square, encoding=".png")
    cal, bridge = _viewport_upload(mocker, tmp_path, wrong if pending else None)
    cal.screen_dimension.update(width=390, height=844)
    bridge.wait_screenshot.return_value = wrong

    if pending:
        assert measure_viewport_shift(cal, bridge).screenshot_width == 1170
        bridge.wait_screenshot.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="current screen dimensions"):
            measure_viewport_shift(cal, bridge, fresh=True)
    assert cache.read_bytes() == cached


def test_regression_cache_replace_failure_preserves_measurement_and_previous_bytes(
    mocker, tmp_path
) -> None:
    cache = tmp_path / "viewport.img"
    original = _orange_square_image()
    cache.write_bytes(original)
    cal, bridge = _viewport_upload(
        mocker, tmp_path, _orange_square_image(actual_cy=775)
    )
    mocker.patch.object(Path, "replace", side_effect=OSError("disk full"))

    transform = measure_viewport_shift(cal, bridge, fresh=True)

    assert cal.viewport_shift is transform
    assert transform.offset_y > 50
    assert cache.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_measure_viewport_shift_survives_cache_directory_failure(
    mocker, tmp_path
) -> None:
    cal, bridge = _viewport_upload(mocker, tmp_path, _orange_square_image())
    mocker.patch.object(Path, "mkdir", side_effect=OSError("permission denied"))

    transform = measure_viewport_shift(cal, bridge, fresh=True)

    assert cal.viewport_shift is transform


def test_measure_viewport_shift_cancelled_cache_write_preserves_previous_shift(
    mocker, tmp_path
) -> None:
    cal, bridge = _viewport_upload(mocker, tmp_path, _orange_square_image())
    previous = cal.viewport_shift
    mocker.patch.object(Path, "replace", side_effect=KeyboardInterrupt("cancelled"))

    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        measure_viewport_shift(cal, bridge, fresh=True)

    assert cal.viewport_shift is previous
    assert not (tmp_path / "viewport.img").exists()
    assert list(tmp_path.glob("*.tmp")) == []
