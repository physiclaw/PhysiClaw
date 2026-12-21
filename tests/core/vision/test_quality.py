"""Tests for `physiclaw.core.vision.quality` — AF/AE failure detection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from physiclaw.core.vision import quality
from physiclaw.core.vision.quality import (
    BLUR_NOTE,
    DARK_MEDIAN_LUMA,
    DARK_NOTE,
    DARK_P99_LUMA,
    NORMALIZED_WIDTH,
    QualityMonitor,
    QualityReport,
    assess,
    laplacian_variance,
)
from tests.support.assertions import present


def _checkerboard(
    h: int = 200, w: int = 100, lo: int = 0, hi: int = 120, cell: int = 2
) -> np.ndarray:
    """Sharp synthetic frame — a fine checkerboard has huge Laplacian variance."""
    yy, xx = np.indices((h, w))
    gray = np.where(((yy // cell) + (xx // cell)) % 2 == 0, hi, lo).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


def _flat(h: int = 200, w: int = 100, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_laplacian_variance_for_uniform_image_is_zero() -> None:
    img = _flat()

    assert laplacian_variance(img) == 0.0


def test_laplacian_variance_for_image_with_strong_edges_is_higher() -> None:
    assert laplacian_variance(_checkerboard()) > 100.0


# ---------- assess ----------


def test_sharp_normal_frame_is_ok() -> None:
    r = assess(_checkerboard())
    assert not r.blurry
    assert not r.blown


def test_flat_frame_cannot_establish_focus_or_escalate_to_hardware_advice() -> None:
    r = assess(_flat())
    assert r.sharpness == 0.0
    assert not r.is_sharp() and not r.blurry
    monitor = QualityMonitor()
    for _ in range(quality.PERSIST_AFTER + 1):
        assert monitor.observe(r) == f"⚠ camera: {quality.LOW_DETAIL_NOTE}"
    assert monitor.streak == 0


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("background, ink", [(145, 65), (55, 220)])
def test_same_sparse_target_sharp_and_out_of_focus(scale, background, ink):
    frame = _flat(960 * scale, 480 * scale, background)
    cv2.circle(
        frame, (240 * scale, 480 * scale), 22 * scale, (ink,) * 3, -1, cv2.LINE_AA
    )
    sharp = assess(frame)
    assert sharp.sharpness == laplacian_variance(frame) < quality.BLUR_THRESHOLD
    assert sharp.is_sharp() and not sharp.blurry
    assert not sharp.is_sharp(float("inf"))
    assert QualityMonitor().observe(sharp) is None

    blurred = assess(cv2.GaussianBlur(frame, (0, 0), 1.6 * scale))
    assert blurred.blurry and not blurred.is_sharp()
    assert BLUR_NOTE in present(QualityMonitor().observe(blurred))


@pytest.mark.parametrize("kernel", [np.ones((1, 9)), np.ones((9, 1)), np.eye(9)])
def test_motion_blur_on_sparse_text_cannot_pass_on_one_direction(kernel):
    frame = np.full((960, 480), 150, np.uint8)
    cv2.putText(
        frame, "Tap", (200, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, 55, 2, cv2.LINE_AA
    )
    assert assess(frame).is_sharp()
    assert not assess(cv2.filter2D(frame, -1, kernel / 9)).is_sharp()


def test_sensor_noise_cannot_confirm_focus_on_blank_or_soft_text():
    background = np.full((960, 480), 130, np.uint8)
    text = background.copy()
    cv2.putText(
        text, "Hello", (180, 480), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 20, 3, cv2.LINE_AA
    )
    noise = np.random.default_rng(11).normal(0, 2, background.shape)

    def noisy(frame):
        return assess(np.clip(np.rint(frame + noise), 0, 255).astype(np.uint8))

    blank = noisy(background)
    soft = noisy(cv2.GaussianBlur(text, (0, 0), 2.0))
    assert blank.sharpness > quality.BLUR_THRESHOLD and not blank.is_sharp()
    assert blank.edge_focus == "unknown" and not blank.blurry
    assert soft.sharpness > quality.BLUR_THRESHOLD and soft.blurry
    assert noisy(text).is_sharp()


def test_faint_edges_still_distinguish_sharp_from_soft_and_featureless() -> None:
    frame = np.full((960, 480), 90, np.uint8)
    frame[280:355, 120:260] = 54
    assert assess(frame).is_sharp()
    assert assess(cv2.GaussianBlur(frame, (0, 0), 1.6)).blurry
    frame[280:355, 120:260] = 84
    assert assess(frame).edge_focus == "unknown"


def test_status_bar_glint_and_lone_line_are_insufficient_evidence() -> None:
    frame = np.full((960, 480), 150, np.uint8)
    frame[10:40, 50:110] = 75
    frame[470:490, 230:250] = 255
    assert assess(frame).edge_focus == "unknown"
    frame[470:490, 230:250] = 150
    frame[320:322, 80:400] = 80
    assert assess(frame).edge_focus == "unknown"


def test_sparse_edges_do_not_override_washed_exposure() -> None:
    frame = np.full((960, 480), 240, np.uint8)
    frame[460:500, 220:260] = 45
    report = assess(frame)
    assert report.is_sharp() and report.blown
    warning = present(QualityMonitor().observe(report))
    assert quality.BLOWN_NOTE in warning
    assert "100% highlights" in warning
    assert "0% of the view" not in warning


def test_white_patches_on_dark_screen_are_blown() -> None:
    # Blown-out dock/icons on a dark home screen: sharp texture, dark
    # median, but a big clipped-white region.
    frame = _checkerboard()
    frame[:50, :, :] = 255  # top 25% burned to white
    r = assess(frame)
    assert r.clip_pct == pytest.approx(0.25, abs=0.01)
    assert r.median_luma < quality.BLOWN_MEDIAN_LUMA
    assert r.blown


def test_legit_white_page_is_not_blown() -> None:
    # A well-exposed white page (chat, order form) clips its background
    # legitimately — median is white, so the two-factor rule passes it.
    frame = _flat(value=255)
    frame[80:120, :, :] = _checkerboard(40, 100)[:, :, :]  # dark text band
    r = assess(frame)
    assert r.clip_pct > quality.BLOWN_CLIP_PCT
    assert not r.blown


def test_washed_white_ui_below_strict_clip_is_blown() -> None:
    # The 2026-07 miss: a white UI (WeChat chat) overexposed so the
    # background sits at ~240 — in the detail-destroyed highlight band
    # (>=225) but UNDER the strict 250 clip, and featureless. The old
    # median>=250 / clip>=250 clauses all slipped it; the highlight-
    # fraction clause catches it.
    frame = _flat(value=240)
    r = assess(frame)
    assert r.clip_pct == 0.0  # nothing at >=250, so the clip clauses are blind
    assert r.highlight_pct >= quality.WASHED_HIGHLIGHT_PCT
    assert r.sharpness < quality.BLUR_THRESHOLD
    assert r.blown


def test_hot_but_readable_white_page_is_not_blown() -> None:
    # Same highlight band, but a readable page: its text carries edges,
    # so sharpness clears the blur floor and the washed clause holds off —
    # the sharpness guard, not a luma cutoff, is what distinguishes them.
    frame = _flat(value=240)
    frame[80:120, :, :] = _checkerboard(40, 100)[:, :, :]  # dark text band
    r = assess(frame)
    assert r.highlight_pct >= quality.WASHED_HIGHLIGHT_PCT
    assert r.sharpness >= quality.BLUR_THRESHOLD
    assert not r.blown


def _burned_icon_grid(background: int) -> np.ndarray:
    """3x4 grid of solid clipped squares — burned app icons — on the
    given background. Icon area fraction ~2% (inside the blob band)."""
    frame = np.full((400, 200, 3), background, dtype=np.uint8)
    for row in range(3):
        for col in range(4):
            y, x = 40 + row * 100, 10 + col * 48
            frame[y : y + 40, x : x + 40] = 255
    return frame


def test_icon_grid_white_out_blown_despite_white_median() -> None:
    # The failure the histogram rule cannot see (2026-07 sessions):
    # burned icons on a bright page — median >= 200 reads as a legit
    # white page, but the blob signature catches the grid.
    r = assess(_burned_icon_grid(background=210))
    assert r.median_luma >= quality.BLOWN_MEDIAN_LUMA  # histogram rule blind
    assert r.white_blobs >= quality.BLOWN_BLOB_COUNT
    assert r.blown


def test_icon_grid_white_out_blown_on_dark_background_too() -> None:
    r = assess(_burned_icon_grid(background=30))
    assert r.white_blobs >= quality.BLOWN_BLOB_COUNT
    assert r.blown


def test_icon_blob_filter_rejects_bars_and_page_sized_regions() -> None:
    # A clipped long bar (wrong aspect) and a clipped half-page (above
    # the area band) are not icon blobs — and with a white median the
    # frame stays un-blown, mirroring a legit bright page.
    frame = np.full((400, 200, 3), 30, dtype=np.uint8)
    frame[50:70, 10:190] = 255  # bar: aspect 9
    frame[200:400, :] = 255  # half page: area fraction 0.5
    r = assess(frame)
    assert r.white_blobs == 0
    assert not r.blown


def test_legit_white_page_has_no_icon_blobs() -> None:
    frame = _flat(value=255)
    frame[80:120, :, :] = _checkerboard(40, 100)[:, :, :]
    assert assess(frame).white_blobs < quality.BLOWN_BLOB_COUNT


def test_assess_matches_report_fields() -> None:
    frame = _flat(value=30)
    r = assess(frame)
    assert r.median_luma == 30.0
    assert r.clip_pct == 0.0


def test_sharpness_score_survives_a_higher_resolution_camera() -> None:
    # The same physical screen captured at 2× sensor resolution (features
    # twice as many pixels wide) must score in the same regime — that's
    # what normalizing to NORMALIZED_WIDTH is for. Without it the fixed
    # BLUR_THRESHOLD calibrated on one rig wouldn't transfer to another.
    base = _checkerboard(960, NORMALIZED_WIDTH, cell=2)
    double = _checkerboard(1920, NORMALIZED_WIDTH * 2, cell=4)
    r_base, r_double = assess(base), assess(double)
    assert not r_base.blurry and not r_double.blurry
    assert r_double.sharpness == pytest.approx(r_base.sharpness, rel=0.25)


def test_blurry_high_resolution_frame_still_flagged() -> None:
    big = _checkerboard(1920, NORMALIZED_WIDTH * 2, cell=4)
    blurred = cv2.GaussianBlur(big, (31, 31), 10)
    # This much blur destroys all texture. It still fails the capture gate.
    assert not assess(blurred).is_sharp()


def test_narrow_frame_is_not_upscaled_into_false_blur() -> None:
    # Crops below NORMALIZED_WIDTH are scored as-is: interpolating them up
    # would smooth genuinely sharp pixels into a false blur verdict.
    r = assess(_checkerboard(200, 100, cell=2))
    assert not r.blurry


def test_exposure_stats_stable_under_normalization() -> None:
    # The blown-highlights verdict must not shift with camera resolution.
    frame = _checkerboard(1920, NORMALIZED_WIDTH * 2, cell=4)
    frame[:480, :, :] = 255  # top 25% burned to white
    r = assess(frame)
    assert r.clip_pct == pytest.approx(0.25, abs=0.02)
    assert r.blown


# ---------- QualityMonitor ----------


def _bad() -> QualityReport:
    return QualityReport(sharpness=10.0, clip_pct=0.0, median_luma=100.0)


def _blown() -> QualityReport:
    return QualityReport(sharpness=500.0, clip_pct=0.3, median_luma=100.0)


def _good() -> QualityReport:
    return QualityReport(sharpness=500.0, clip_pct=0.0, median_luma=100.0)


def test_good_view_returns_none() -> None:
    assert QualityMonitor().observe(_good()) is None


def test_blurry_view_warns_with_blur_note() -> None:
    line = QualityMonitor().observe(_bad())
    assert line is not None
    assert line.startswith("⚠ camera:")
    assert quality.BLUR_NOTE in line
    assert quality.UNRELIABLE_NOTE in line


def test_blown_view_warns_with_clip_percentage() -> None:
    line = QualityMonitor().observe(_blown())
    assert line is not None
    assert quality.BLOWN_NOTE in line
    assert "30%" in line


def test_both_issues_join_in_one_line() -> None:
    r = QualityReport(sharpness=10.0, clip_pct=0.3, median_luma=100.0)
    line = QualityMonitor().observe(r)
    assert line is not None
    assert quality.BLUR_NOTE in line
    assert quality.BLOWN_NOTE in line


def test_transient_bad_view_does_not_escalate() -> None:
    m = QualityMonitor()
    line = m.observe(_bad())
    assert line is not None
    assert "report it to your user" not in line


def test_persistent_bad_views_escalate_to_user_reminder() -> None:
    m = QualityMonitor()
    lines = [m.observe(_bad()) for _ in range(quality.PERSIST_AFTER)]
    assert lines[-2] is not None
    assert "report it to your user" not in lines[-2]
    assert lines[-1] is not None
    assert "report it to your user" in lines[-1]
    assert f"{quality.PERSIST_AFTER} in a row" in lines[-1]


def test_good_view_resets_the_streak() -> None:
    m = QualityMonitor()
    for _ in range(quality.PERSIST_AFTER):
        m.observe(_bad())
    assert m.observe(_good()) is None
    # Streak restarted — the next bad view warns softly again.
    assert "report it to your user" not in present(m.observe(_bad()))


def test_different_camera_problems_do_not_escalate_as_one_persistent_issue() -> None:
    monitor = QualityMonitor()
    for report in (_bad(), _blown(), _bad(), assess(_flat(value=4)), _bad()):
        assert "report it to your user" not in present(monitor.observe(report))
        assert monitor.streak == 1


def test_persistent_washout_survives_intermittent_blur():
    monitor = QualityMonitor()
    both = QualityReport(sharpness=10, clip_pct=0.3, median_luma=100)
    lines = [
        present(monitor.observe(both if index % 2 else _blown()))
        for index in range(quality.PERSIST_AFTER)
    ]
    assert "report it to your user" in lines[-1]
    assert monitor.streak == quality.PERSIST_AFTER
    monitor.observe(_bad())
    assert monitor.streak == 1


def test_streak_counts_the_same_warning_on_consecutive_views() -> None:
    m = QualityMonitor()
    assert m.streak == 0
    m.observe(_blown())
    m.observe(_blown())
    assert m.streak == 2
    m.observe(_good())
    assert m.streak == 0


# ---------- dark-mode content and underexposure ----------


def _dark_timer(ink: int, scale: int = 1) -> np.ndarray:
    frame = np.full((960 * scale, 480 * scale), 5, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for (x, y), text in [((47, 187), "Timer"), ((278, 480), "15:00")]:
        xy = x * scale, y * scale
        cv2.putText(frame, text, xy, font, scale, ink, 2 * scale, cv2.LINE_AA)
    return frame


def test_sparse_dark_timer_below_both_global_thresholds_is_readable() -> None:
    report = assess(_dark_timer(165))
    assert report.p99_luma < DARK_P99_LUMA
    assert report.sharpness < quality.BLUR_THRESHOLD
    assert report.is_sharp() and not report.dark
    assert QualityMonitor().observe(report) is None


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("ink", [quality.CLIP_LUMA - 1, quality.CLIP_LUMA, 255])
def test_thin_white_text_stays_readable_across_clipping_threshold(scale, ink):
    report = assess(_dark_timer(ink, scale))
    assert (report.clip_pct > 0) == (ink >= quality.CLIP_LUMA)
    assert report.p99_luma < DARK_P99_LUMA
    assert report.lit_detail and not report.dark
    assert QualityMonitor().observe(report) is None


def test_defocused_lit_text_warns_about_blur_instead_of_exposure() -> None:
    report = assess(cv2.GaussianBlur(_dark_timer(230), (0, 0), 1.6))
    assert report.p99_luma < DARK_P99_LUMA
    assert report.blurry and not report.dark
    warning = present(QualityMonitor().observe(report))
    assert BLUR_NOTE in warning and DARK_NOTE not in warning


def test_dim_sharp_text_still_warns_about_exposure() -> None:
    report = assess(_dark_timer(70))
    assert report.is_sharp() and report.dark
    assert DARK_NOTE in present(QualityMonitor().observe(report))


def test_scattered_hot_pixels_cannot_hide_underexposure() -> None:
    frame = np.full((960, 480), 3, np.uint8)
    frame[100:-100:18, 60:-60:17] = 180
    report = assess(frame)
    assert report.sharpness > quality.BLUR_THRESHOLD
    assert report.dark


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("radius", [5, 11])
def test_status_icons_reflections_and_a_line_do_not_light_a_dark_screen(scale, radius):
    frame = np.full((960, 480), 3, np.uint8)
    frame[20:38, 25:90] = 220
    frame[925:930, 100:380] = 210
    frame[450:453, 50:420] = 190

    def resize() -> np.ndarray:
        return cv2.resize(
            frame, (480 * scale, 960 * scale), interpolation=cv2.INTER_NEAREST
        )

    assert assess(resize()).dark
    frame[450:453, 50:420] = 3
    cv2.circle(frame, (75, 320), 20, 210, thickness=4)
    assert assess(resize()).dark
    for x, y in [(200, 120), (300, 460), (70, 720)]:
        cv2.circle(frame, (x, y), radius, 255, -1, cv2.LINE_AA)
    assert assess(resize()).dark


def test_dark_requires_missing_highlights_not_just_low_median() -> None:
    # Correctly-exposed dark-mode UI (black background, white text)
    # meters a low median but carries near-white text — it is NOT
    # underexposed; calling it dark would false-alarm the rig warning
    # streak and fire tunes on every dark-themed app.
    dark_ui = QualityReport(
        sharpness=400.0, clip_pct=0.01, median_luma=7.0, p99_luma=250.0
    )
    crushed = QualityReport(
        sharpness=20.0, clip_pct=0.0, median_luma=7.0, p99_luma=40.0
    )

    assert dark_ui.dark is False
    assert crushed.dark is True


def test_assess_measures_highlights_for_the_dark_axis() -> None:
    # Black frame with a solid bright block (dark-mode text stand-in):
    # p99 must clear the highlight floor so `dark` stays False.
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:20, :20] = 230

    report = assess(frame)

    assert report.median_luma < DARK_MEDIAN_LUMA
    assert report.p99_luma >= DARK_P99_LUMA
    assert report.dark is False


def test_saturated_frame_is_blown_despite_white_median() -> None:
    # A manual value held from a far dimmer scene nukes the whole frame:
    # median >= 250 evades the two-factor rule and a page-sized clipped
    # region is not icon-shaped — the saturation clause must catch it,
    # or nothing ever corrects the exposure.
    nuked = QualityReport(
        sharpness=1.0, clip_pct=0.99, median_luma=254.0, p99_luma=255.0
    )

    assert nuked.blown is True


def test_monitor_reports_dark_instead_of_blur() -> None:
    # Low light can hide sharp edges. Check the display before judging focus.
    monitor = QualityMonitor()
    crushed = QualityReport(sharpness=20.0, clip_pct=0.0, median_luma=7.0)

    line = monitor.observe(crushed)

    assert line is not None and DARK_NOTE in line
    assert BLUR_NOTE not in line


def test_uniform_saturated_frame_is_blown() -> None:
    # The morning white-out: a manual value held from a dim night scene
    # nukes the lit screen featureless — white median, heavy clip, no
    # edges. Median >= 250 evades the two-factor rule and a page-sized
    # region is not icon-shaped; the saturation clause must catch it.
    frame = np.full((200, 100, 3), 255, dtype=np.uint8)

    r = assess(frame)

    assert r.blown


def test_glint_does_not_defeat_the_dark_axis() -> None:
    # A ~1% specular glint at 255 would pin a raw p99 and mechanically
    # disarm `dark` on a genuinely crushed frame — the highlight axis
    # excludes clipped pixels.
    frame = np.full((200, 100, 3), 5, dtype=np.uint8)
    frame[:4, :50] = 255  # glint: 1% of the crop

    r = assess(frame)

    assert r.dark
