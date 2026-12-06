"""Camera-view quality assessment — is autofocus / auto-exposure failing?

The camera's AF/AE run in firmware and the OS backend; OpenCV can neither
rely on controlling them (AVFoundation exposes no exposure props at all,
Windows MSMF/DSHOW drivers honor them inconsistently) nor detect their
failure except from the pixels. So this module judges the frames:

- **Blur** (autofocus failed, lens smudged, rig bumped): variance of the
  Laplacian, same estimator the orchestrator's grab-retry uses. Sharp
  phone-screen crops score 300+; out-of-focus drops under 80.
- **Blown highlights** (auto-exposure failed, or glare on the glass):
  fraction of pixels clipped to near-white. A plain clip fraction can't
  work alone — a well-exposed white page (chat, order form) legitimately
  clips its background — so the rule is two-factor: lots of clipped
  pixels on a screen whose MEDIAN is not white. That is the signature of
  icons/dock burned to white blobs on a dark home screen or Spotlight
  overlay, which is exactly the failure that strands the agent.

  A white-out whose median itself crosses 200 (AE caught mid-swing
  right after a dark→bright screen flip) evades the two-factor rule —
  and no luma MEDIAN can separate it from a legit white page (measured
  2026-07: a readable chat page clips MORE than a nuked home screen).
  So the defenses key on FEATURELESSNESS instead: WASHED — a large
  highlight fraction that is featureless folds into `blown` (see the
  HIGHLIGHT_LUMA constant); STRUCTURE — the icon-grid variant is many
  icon-sized solid clipped blobs (`clipped_icon_blobs`), also `blown`;
  and ACQUISITION — `GestureObserver.with_view` detects the brightness
  flip from the before/after median jump and re-settles the grab.

Thresholds were calibrated on real session frames (2026-07): a bad-rig
corpus (Windows, overexposed + glare) vs a good-rig corpus (macOS). At
`clip > 12% and median < 200` the rule flagged ~25% of bad-rig frames —
precisely its dark-screen views — and 1.5% of good-rig frames (that one
had genuine glare washout, so the warning was fair).

`QualityMonitor` composes the agent-facing ⚠ line and tracks how long
the problem has persisted: transient hits (one AF hunt, one bright
animation) warn softly; a streak means the rig itself needs attention,
so the line escalates to "report this to your user".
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
    """Variance of Laplacian — a focus/blur estimate. Higher = sharper.

    Accepts a BGR or already-gray frame; frames wider than
    NORMALIZED_WIDTH are downscaled first so scores are comparable
    across cameras and resolutions. Sharp phone screenshots with
    text/icons typically score 300+; severe motion blur or out-of-focus
    drops it under 80. Run on the cropped phone-screen region —
    backgrounds (cutting mat, ruler) contain their own edges that would
    mask real blur on the screen.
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
# Two-factor blown-highlights rule — see module docstring for calibration.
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
    """Fraction of pixels at or above `thresh` — the shape shared by the
    clip (>=CLIP_LUMA) and highlight (>=HIGHLIGHT_LUMA) metrics."""
    return float((gray >= thresh).mean())


def clipped_icon_blobs(gray: np.ndarray) -> int:
    """Count icon-like clipped blobs — the icon-grid white-out signature.

    Connected components of the >= CLIP_LUMA mask, kept when icon-sized
    (area within the BLOB_*_AREA_FRAC band), solid (bbox fill >=
    BLOB_MIN_FILL) and roughly square (BLOB_ASPECT). See the constants
    above for the calibration. Runs on the grayscale crop."""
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
    # 99th-percentile gray level — the highlight axis that separates
    # underexposure from dark content (see DARK_P99_LUMA). Defaults to
    # 0.0 ("no highlights") so hand-built low-median reports read dark.
    p99_luma: float = 0.0
    # Fraction of pixels >= HIGHLIGHT_LUMA — the washed-white signal (see
    # the `blown` saturation clause). Defaults to 0.0 so hand-built reports
    # read un-washed.
    highlight_pct: float = 0.0

    @property
    def blurry(self) -> bool:
        return self.sharpness < BLUR_THRESHOLD

    @property
    def dark(self) -> bool:
        """Underexposed: content crushed to black — a low median AND no
        bright pixels. Correctly-exposed dark-mode content (median ~7
        with near-white text) is NOT dark: its p99 clears the highlight
        floor. Underexposed frames are always low-sharpness too —
        consumers should report dark INSTEAD of blurry, or a camera
        problem gets blamed for an exposure one."""
        return self.median_luma < DARK_MEDIAN_LUMA and self.p99_luma < DARK_P99_LUMA

    @property
    def blown(self) -> bool:
        """Four failure signatures, any one:
        - the two-factor histogram rule (clipped pixels on a non-white
          median), which a white-median frame evades by construction;
        - the icon-grid white-out (many icon-sized clipped blobs), which
          catches white-median catastrophes when the burned content is
          icon-shaped;
        - wall-to-wall clip (>= SATURATED_CLIP_PCT), the gross case;
        - washed white: a large highlight fraction (>= WASHED_HIGHLIGHT_PCT
          at HIGHLIGHT_LUMA) that is featureless (below the blur floor) —
          see the HIGHLIGHT_LUMA constant for the rationale."""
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
    """Measure a cropped phone-screen BGR frame.

    Run on the crop, not the raw camera frame — the background (cutting
    mat, desk) carries its own edges and shadows that would mask screen
    blur and skew the luma stats.

    Sharpness goes through `laplacian_variance`, which normalizes wide
    frames to NORMALIZED_WIDTH so the score is comparable across cameras
    and resolutions. The luma stats are distribution-shaped and scale-
    independent, so they read the native crop directly.
    """
    gray = grayscale(frame)
    # The highlight axis excludes clipped pixels: a small specular
    # glint (>=1% of the crop at 255) would otherwise pin p99 and
    # mechanically defeat `dark` on a genuinely crushed frame. Real
    # readable highlights (white text through camera optics) spread
    # across 180-249 and survive the mask; an all-clipped frame is
    # bright by definition.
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
    """Turns per-view reports into the agent-facing ⚠ line.

    Stateful across views (peeks and gesture views share one monitor) so
    persistence can escalate; any good view resets the streak.
    """

    def __init__(self) -> None:
        self._streak = 0

    @property
    def streak(self) -> int:
        """Consecutive bad views so far (0 after any good view) — handed
        to the orchestration layer's quality callback as context for its
        re-tune decisions and logs."""
        return self._streak

    def observe(self, report: QualityReport) -> str | None:
        """Return the ⚠ warning line for a bad view, else None."""
        issues: list[str] = []
        if report.dark:
            # Dark takes the blur slot: a crushed-black frame always
            # meters blurry, and naming the sharpness would steer the
            # agent at the camera when the problem is light.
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
