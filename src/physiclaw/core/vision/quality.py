"""Check whether the camera captured a readable phone screen.

Measure sharpness and brightness on the screen crop so the desk and rig do
not affect the result. Bright text helps distinguish a dark interface from
underexposure. Edges and the shape of clipped regions help distinguish a
white page from glare or overexposure. Repeated evidence of the same
problem triggers a stronger warning.
"""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from physiclaw.common.config import CONFIG
from physiclaw.core.vision.preprocess import grayscale, resize_to_width

# Laplacian variance depends on scale. Cap width at the calibration size and
# avoid upscaling, which can introduce false blur.
NORMALIZED_WIDTH = 480


def laplacian_variance(frame: np.ndarray) -> float:
    """Estimate sharpness from edges in a BGR or grayscale phone-screen crop.

    Higher scores indicate sharper edges. Wide crops are downscaled to the
    width used to calibrate the blur threshold.
    """
    gray = resize_to_width(grayscale(frame), NORMALIZED_WIDTH)
    return float(_laplacian(gray).var())


def _laplacian(gray: np.ndarray) -> np.ndarray:
    return cv2.Laplacian(gray, cv2.CV_16S)


# Use the same blur threshold for capture retries and the final quality check.
BLUR_THRESHOLD = CONFIG.vision.blur_threshold

# A few sharp glyphs can occupy far too little of the screen to clear the
# whole-frame threshold. Only use local evidence on sparse, low-scoring views.
EdgeFocus = Literal["sharp", "soft", "unknown"]
_CONTRAST_WINDOW = np.ones((9, 9), np.uint8)
_MIN_CONTRAST = 40
_FAINT_CONTRAST = 32
_MIN_EDGE_PIXELS = 64  # per direction
_MIN_EDGE_SPAN = 32  # pixels at normalized width
_MAX_EDGE_FRACTION = 0.05
_MIN_STEEP_FRACTION = 0.40
_MIN_DIRECTION_FRACTION = 0.35


def _focus_scores(gray: np.ndarray) -> tuple[float, float, EdgeFocus | None]:
    """Keep the raw calibration metric, but exclude noise in flat areas from focus."""
    lap = _laplacian(gray)
    raw = float(lap.var())
    # Grain can raise the variance above the threshold on a blank page.
    # Smooth only the contrast estimate. Measure the actual edges on raw pixels.
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.5)
    contrast = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, _CONTRAST_WINDOW)
    mask = (contrast >= _FAINT_CONTRAST).astype(np.uint8)
    score = min(raw, cv2.norm(lap, cv2.NORM_L2SQR, mask) / gray.size)
    local = _edge_focus(gray, contrast) if score < BLUR_THRESHOLD else None
    return raw, score, local


def _detail_span(coords: tuple[np.ndarray, ...]) -> tuple[float, float]:
    """Return the longest and shortest spans, ignoring isolated outliers."""
    low, high = np.percentile(coords, (5, 95), axis=1)
    span = high - low
    return span.max(), span.min()


def _edge_focus(gray: np.ndarray, contrast: np.ndarray) -> EdgeFocus:
    """Check edge steepness independently of the amount of blank background."""
    h, w = gray.shape
    # Exclude the status bar, screen outline and rounded corners.
    roi = np.s_[int(0.06 * h) : h - int(0.04 * h), w // 20 : w - w // 20]
    inset = gray[roi]
    contrast = contrast[roi]
    if contrast.max() < _FAINT_CONTRAST:
        return "unknown"

    # A 3x3 Sobel response on an abrupt axis-aligned step is 4 times its
    # contrast. Count transitions spanning at least 25% of the local range
    # and ask how many span 60% or more over the same two-pixel distance.
    dx = cv2.Sobel(inset, cv2.CV_32F, 1, 0, scale=0.25)
    dy = cv2.Sobel(inset, cv2.CV_32F, 0, 1, scale=0.25)
    slope = cv2.magnitude(dx, dy)
    transitions = slope >= contrast * np.float32(0.25)
    edges = (contrast >= _MIN_CONTRAST) & transitions
    # Severe defocus can attenuate an entire page below the normal contrast
    # floor. Use fainter edges only when too few stronger ones survive.
    count = np.count_nonzero(edges)
    if count < 2 * _MIN_EDGE_PIXELS:
        edges = (contrast >= _FAINT_CONTRAST) & transitions
        count = np.count_nonzero(edges)
    if count > _MAX_EDGE_FRACTION * inset.size:
        return "soft"
    if count < 2 * _MIN_EDGE_PIXELS:
        return "unknown"

    # Motion along one axis can leave perpendicular gradients sharp.
    coords = np.nonzero(edges)
    horizontal = np.abs(dx[coords]) > np.abs(dy[coords])
    x_count = np.count_nonzero(horizontal)
    if min(x_count, count - x_count) < _MIN_EDGE_PIXELS:
        return "unknown"
    # A single small glint can have many crisp edge pixels.
    longest, _ = _detail_span(coords)
    if longest < _MIN_EDGE_SPAN:
        return "unknown"
    steep = slope[coords] >= 0.60 * contrast[coords]
    # Focused thin glyphs on the phone measured 44% / 39% along the two
    # axes. Give both equal weight, with a floor to catch directional smear.
    x_fraction = steep[horizontal].mean()
    y_fraction = steep[~horizontal].mean()
    if (
        min(x_fraction, y_fraction) < _MIN_DIRECTION_FRACTION
        or (x_fraction + y_fraction) / 2 < _MIN_STEEP_FRACTION
    ):
        return "soft"
    return "sharp"


# A pixel this bright is treated as clipped (detail destroyed).
CLIP_LUMA = 250
# Exposure tuning and dark-frame detection must agree on the median floor.
DARK_MEDIAN_LUMA = 25.0
# Readable dark mode can have a median near 7. Bright text (p99 near 250)
# distinguishes it from underexposure.
DARK_P99_LUMA = 180.0
# Clock's dark mode had readable white strokes with a whole-screen p99 of
# 130–176. Require contrast and spatial support before accepting sparse text.
_FOREGROUND_LUMA = 150
_FOREGROUND_CONTRAST = 64
_MIN_FOREGROUND_FRACTION = 0.0005
# Near-total clipping catches white frames that evade the median
# and icon checks.
SATURATED_CLIP_PCT = 0.95
# Washed-out screens can fall below strict clipping. Highlights covered 86–91%
# of washed-out WeChat frames versus at most 27% of good frames. Require low
# sharpness too, since readable white pages retain text edges.
HIGHLIGHT_LUMA = 225
WASHED_HIGHLIGHT_PCT = CONFIG.vision.washed_highlight_pct
# Clipped areas on a darker background can indicate glare.
BLOWN_CLIP_PCT = CONFIG.vision.blown_clip_pct
BLOWN_MEDIAN_LUMA = CONFIG.vision.blown_median_luma

# Filter by area and shape to reject white pages and irregular gaps
# between cards. Overexposed home screens had 14 qualifying blobs versus
# at most two on good frames.
BLOB_MIN_AREA_FRAC = 0.002  # of the crop, ~half an app icon
BLOB_MAX_AREA_FRAC = 0.08  # ~a 2x2 widget; a white page is far bigger
BLOB_MIN_FILL = 0.8  # solid rounded square, not a ragged fragment
BLOB_ASPECT = (0.6, 1.6)  # roughly square
BLOWN_BLOB_COUNT = CONFIG.vision.blown_blob_count

# Consecutive views with the same problem before asking the agent to report it.
PERSIST_AFTER = 3

_CHECK_FOCUS = "check whether text stays soft with the phone still"
_CHECK_DISPLAY = "check whether the display is awake and text is visible"

# Agent-facing fragments — pinned by tests; edits change agent behavior.
BLUR_NOTE = f"image blurry — {_CHECK_FOCUS}"
LOW_DETAIL_NOTE = "Too little detail to judge focus. Check again on a screen with text."
BLOWN_NOTE = "washed out to white — auto-exposure failed or glare on the screen"
DARK_NOTE = f"image dark — {_CHECK_DISPLAY}"
UNRELIABLE_NOTE = "labels in this view may be wrong or missing"
PERSIST_REMINDER = (
    "The same camera warning appeared {n} in a row. If the display is still "
    "unreadable, report it to your user instead of retrying blind."
)


def _low_luma(median: float, p99: float) -> bool:
    return median < DARK_MEDIAN_LUMA and p99 < DARK_P99_LUMA


def _has_lit_detail(gray: np.ndarray) -> bool:
    """Find sparse foreground on a dark page, independently of lens focus."""
    h, w = gray.shape
    # Exclude the status bar, bottom navigation and screen rim. Work at
    # native resolution so resizing cannot turn clipped glare into text.
    body = gray[int(0.08 * h) : h - int(0.10 * h), w // 20 : w - w // 20]
    peak = body.max()
    if peak < _FOREGROUND_LUMA:
        return False
    radius = max(2, w // 96)
    window = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    bright = (body >= _FOREGROUND_LUMA) & (
        body - cv2.erode(body, window) >= _FOREGROUND_CONTRAST
    )
    if peak >= CLIP_LUMA:
        # White glyphs can clip too. Mask glare and its halo only where a
        # solid clipped patch survives erosion (5×5 at 480 px screen width).
        size = 2 * (radius // 2) + 1
        core = cv2.erode(body, np.ones((size, size), np.uint8))
        bright &= cv2.dilate(core, window) < CLIP_LUMA
    # Reject isolated hot pixels before counting the foreground or its spread.
    supported = cv2.medianBlur(bright.astype(np.uint8), 3)
    if cv2.countNonZero(supported) < max(64, body.size * _MIN_FOREGROUND_FRACTION):
        return False
    # A lone reflection, thin line or floating button is weak evidence.
    longest, shortest = _detail_span(np.nonzero(supported))
    return bool(longest >= 0.20 * w and shortest >= 0.02 * w)


def clipped_icon_blobs(gray: np.ndarray) -> int:
    """Count solid, roughly square clipped regions the size of app icons."""
    h, w = gray.shape[:2]
    total = h * w
    mask = (gray >= CLIP_LUMA).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    count = 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        frac = area / total
        if not (BLOB_MIN_AREA_FRAC <= frac <= BLOB_MAX_AREA_FRAC):
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area / max(1, bw * bh) < BLOB_MIN_FILL:
            continue
        aspect = bw / max(1, bh)
        if BLOB_ASPECT[0] <= aspect <= BLOB_ASPECT[1]:
            count += 1
    return count


@dataclass(frozen=True)
class QualityReport:
    """Measured quality of one cropped phone-screen frame."""

    sharpness: float  # variance of Laplacian — higher = sharper
    clip_pct: float  # fraction of pixels >= CLIP_LUMA
    median_luma: float  # median gray level, 0-255
    white_blobs: int = 0  # icon-like clipped blobs (clipped_icon_blobs)
    # 99th percentile of unclipped gray levels, or 255 if all pixels are clipped.
    p99_luma: float = 0.0
    # Fraction of pixels at or above HIGHLIGHT_LUMA.
    highlight_pct: float = 0.0
    # Only measured below the global threshold. Keep the raw score for calibration.
    edge_focus: EdgeFocus | None = None
    # Extra foreground evidence when the whole-frame brightness test failed.
    lit_detail: bool = False
    # Manually constructed reports may only have the raw Laplacian variance.
    supported_sharpness: float | None = None

    @property
    def focus_score(self) -> float:
        if self.supported_sharpness is None:
            return self.sharpness
        return self.supported_sharpness

    def is_sharp(self, threshold: float = BLUR_THRESHOLD) -> bool:
        """Allow strong sparse edges at the usual threshold or a less strict one."""
        return self.focus_score >= threshold or (
            threshold <= BLUR_THRESHOLD and self.edge_focus == "sharp"
        )

    @property
    def blurry(self) -> bool:
        """A featureless frame is neither verifiably sharp nor verifiably blurred."""
        return self.edge_focus != "unknown" and not self.is_sharp()

    @property
    def dark(self) -> bool:
        """Whether the screen is dim and lacks visible foreground detail."""
        return _low_luma(self.median_luma, self.p99_luma) and not self.lit_detail

    @property
    def blown(self) -> bool:
        """Whether highlights suggest the screen has lost detail to overexposure.

        Look for near-total clipping, clipped patches against darker content,
        a bright frame with few sharp edges, or many clipped icon-sized regions.
        """
        if self.clip_pct >= SATURATED_CLIP_PCT:
            return True
        if self.clip_pct > BLOWN_CLIP_PCT and self.median_luma < BLOWN_MEDIAN_LUMA:
            return True
        # A sharp reflection or a surviving toolbar cannot rule out washout.
        if (
            self.highlight_pct >= WASHED_HIGHLIGHT_PCT
            and self.focus_score < BLUR_THRESHOLD
        ):
            return True
        return self.white_blobs >= BLOWN_BLOB_COUNT

    @property
    def warning_flags(self) -> tuple[bool, bool, bool]:
        """Dark, blurry and overexposed. Low light can hide otherwise sharp edges."""
        dark = self.dark
        return dark, not dark and self.blurry, self.blown

    @property
    def advice(self) -> str | None:
        """First check for the operator, shared by the console and doctor."""
        dark, blurry, blown = self.warning_flags
        if blown:
            return "Overexposed. Reduce exposure or glare."
        if dark:
            return f"Too dark. {_CHECK_DISPLAY.capitalize()}."
        if blurry:
            return f"Blurry. {_CHECK_FOCUS.capitalize()}."
        if self.edge_focus == "unknown":
            return LOW_DETAIL_NOTE
        return None


def _brightness(gray: np.ndarray) -> tuple[float, float, float]:
    """Measure median, unclipped p99 and clipped fraction at native resolution."""
    if gray.max() < CLIP_LUMA:
        median, p99 = np.percentile(gray, (50, 99))
        return float(median), float(p99), 0.0

    # Exclude glare from p99. A fully clipped frame is treated as bright.
    unclipped = gray[gray < CLIP_LUMA]
    p99 = (
        float(np.percentile(unclipped, 99, overwrite_input=True))
        if unclipped.size
        else 255.0
    )
    return float(np.median(gray)), p99, (gray.size - unclipped.size) / gray.size


def assess(frame: np.ndarray) -> QualityReport:
    """Measure focus and exposure on a phone-screen crop."""
    gray = grayscale(frame)
    sharpness, focus_score, edge_focus = _focus_scores(
        resize_to_width(gray, NORMALIZED_WIDTH)
    )
    median, p99, clip_pct = _brightness(gray)
    # Skip connected components if even one icon cannot fit the clipped area.
    blobs = clipped_icon_blobs(gray) if clip_pct >= BLOB_MIN_AREA_FRAC else 0
    return QualityReport(
        sharpness=sharpness,
        clip_pct=clip_pct,
        median_luma=median,
        white_blobs=blobs,
        p99_luma=p99,
        highlight_pct=np.count_nonzero(gray >= HIGHLIGHT_LUMA) / gray.size,
        supported_sharpness=focus_score,
        edge_focus=edge_focus,
        lit_detail=_low_luma(median, p99) and _has_lit_detail(gray),
    )


class QualityMonitor:
    """Escalate only when the same problem persists across views."""

    def __init__(self) -> None:
        self._streaks = [0, 0, 0]  # dark, blurry, blown

    @property
    def streak(self) -> int:
        """Longest uninterrupted run of any one current warning."""
        return max(self._streaks)

    def observe(self, report: QualityReport) -> str | None:
        """Update the count and return a warning, or None for a good view."""
        issues: list[str] = []
        flags = report.warning_flags
        for i, active in enumerate(flags):
            self._streaks[i] = self._streaks[i] + 1 if active else 0
        dark, blurry, blown = flags
        if dark:
            issues.append(f"{DARK_NOTE} (median {report.median_luma:.0f})")
        elif blurry:
            issues.append(f"{BLUR_NOTE} (focus score {report.focus_score:.1f})")
        if blown:
            # A washed-out white page can have no fully clipped pixels.
            if (
                report.clip_pct <= BLOWN_CLIP_PCT
                and report.highlight_pct >= WASHED_HIGHLIGHT_PCT
            ):
                issues.append(f"{BLOWN_NOTE} ({report.highlight_pct:.0%} highlights)")
            else:
                issues.append(f"{report.clip_pct:.0%} of the view {BLOWN_NOTE}")
        if not issues:
            if report.edge_focus == "unknown":
                return f"⚠ camera: {LOW_DETAIL_NOTE}"
            return None
        line = f"⚠ camera: {'; '.join(issues)} — {UNRELIABLE_NOTE}."
        if self.streak >= PERSIST_AFTER:
            line += " " + PERSIST_REMINDER.format(n=self.streak)
        return line
