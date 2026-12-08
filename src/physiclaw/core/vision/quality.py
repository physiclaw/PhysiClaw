"""Check whether the camera captured a readable phone screen.

Measure sharpness and brightness on the screen crop so the desk and rig do
not affect the result. Bright text helps distinguish a dark interface from
underexposure. Edges and the shape of clipped regions help distinguish a
white page from glare or overexposure. Repeated poor frames trigger a
stronger warning.
"""

from dataclasses import dataclass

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
    return float(cv2.Laplacian(gray, cv2.CV_16S).var())


# Use the same blur threshold for capture retries and the final quality check.
BLUR_THRESHOLD = CONFIG.vision.blur_threshold

# A pixel this bright is treated as clipped (detail destroyed).
CLIP_LUMA = 250
# Exposure tuning and dark-frame detection must agree on the median floor.
DARK_MEDIAN_LUMA = 25.0
# Readable dark mode can have a median near 7. Bright text (p99 near 250)
# distinguishes it from underexposure.
DARK_P99_LUMA = 180.0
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

# Bad views in a row before the warning escalates from "this view is
# unreliable" to "tell your user the rig needs attention".
PERSIST_AFTER = 3

# Agent-facing fragments — pinned by tests; edits change agent behavior.
BLUR_NOTE = "image blurry — the camera or phone moved, or focus calibration is stale"
BLOWN_NOTE = "washed out to white — auto-exposure failed or glare on the screen"
DARK_NOTE = "image dark — the screen is dim/asleep or exposure is stale"
UNRELIABLE_NOTE = "labels in this view may be wrong or missing"
PERSIST_REMINDER = (
    "Bad camera views {n} in a row — the rig needs physical attention: "
    "report it to your user (camera focus, glare / lighting, screen "
    "brightness) instead of retrying blind."
)


def _luma_fraction(gray: np.ndarray, thresh: int) -> float:
    """Return the fraction of grayscale pixels at or above the threshold."""
    return float((gray >= thresh).mean())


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

    @property
    def blurry(self) -> bool:
        return self.sharpness < BLUR_THRESHOLD

    @property
    def dark(self) -> bool:
        """Whether the median and the 99th percentile of unclipped brightness are both low.

        This lets bright text distinguish a readable dark interface from an
        underexposed frame.
        """
        return self.median_luma < DARK_MEDIAN_LUMA and self.p99_luma < DARK_P99_LUMA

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
        if (
            self.highlight_pct >= WASHED_HIGHLIGHT_PCT
            and self.sharpness < BLUR_THRESHOLD
        ):
            return True
        return self.white_blobs >= BLOWN_BLOB_COUNT


def assess(frame: np.ndarray) -> QualityReport:
    """Measure focus and exposure on a phone-screen crop.

    Brightness statistics use the original pixels. Only the sharpness measure
    downscales wide crops.
    """
    gray = grayscale(frame)
    # Exclude clipped glare so a small reflection cannot make a dark screen
    # look readable. A fully clipped frame is treated as bright.
    unclipped = gray[gray < CLIP_LUMA]
    p99 = float(np.percentile(unclipped, 99)) if unclipped.size else 255.0
    return QualityReport(
        sharpness=laplacian_variance(gray),
        clip_pct=_luma_fraction(gray, CLIP_LUMA),
        median_luma=float(np.median(gray)),
        white_blobs=clipped_icon_blobs(gray),
        p99_luma=p99,
        highlight_pct=_luma_fraction(gray, HIGHLIGHT_LUMA),
    )


class QualityMonitor:
    """Build warnings from consecutive poor views. A good view clears the count."""

    def __init__(self) -> None:
        self._streak = 0

    @property
    def streak(self) -> int:
        """Number of consecutive views with a quality warning."""
        return self._streak

    def observe(self, report: QualityReport) -> str | None:
        """Update the count and return a warning, or None for a good view."""
        issues: list[str] = []
        if report.dark:
            # Low light also hides sharp edges. Report the lighting issue first.
            issues.append(f"{DARK_NOTE} (median {report.median_luma:.0f})")
        elif report.blurry:
            issues.append(
                f"{BLUR_NOTE} (sharpness {report.sharpness:.0f} < {BLUR_THRESHOLD:.0f})"
            )
        if report.blown:
            issues.append(f"{report.clip_pct:.0%} of the view {BLOWN_NOTE}")
        if not issues:
            self._streak = 0
            return None
        self._streak += 1
        line = f"⚠ camera: {'; '.join(issues)} — {UNRELIABLE_NOTE}."
        if self._streak >= PERSIST_AFTER:
            line += " " + PERSIST_REMINDER.format(n=self._streak)
        return line
