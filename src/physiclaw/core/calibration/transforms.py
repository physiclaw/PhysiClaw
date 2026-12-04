"""
Calibration results — `ScreenTransforms` (and the `ViewportShift` re-export).

- `ScreenTransforms` holds the final mappings produced by the
  calibration plan: screen 0-1 → GRBL mm and screen 0-1 →
  camera 0-1. These enable coordinate-based tapping.

- `ViewportShift` (produced by `measure_viewport_shift()` in
  `viewport.py`) now lives in `physiclaw.core.geometry` — the
  shared render↔measure contract both bridge and calibration import —
  and is re-exported here so existing importers keep working.

Hardware-orchestration helpers that *use* these transforms (like
edge-trace verification) live in the calibration step modules —
see the `calibrate.py` facade for the map.
"""

import dataclasses
import math

import numpy as np

# Re-exported from core.geometry (its true home) so existing
# importers — `from ...transforms import ViewportShift` — keep working.
# The redundant alias marks it an intentional re-export.
from physiclaw.core.geometry import ViewportShift as ViewportShift
from physiclaw.core.geometry import apply_affine, apply_homography, invert_homography
from physiclaw.core.geometry.screen import require_same_camera_aspect
from physiclaw.core.hardware.arm import X_TRAVEL, Y_TRAVEL

# The canonical off-phone resting spot, in screen-pct (0-1; off-phone values
# allowed): left of the screen, slightly above the top edge. The arm parks
# here between every operation, on clean shutdown, and warm-start re-pins the
# origin from it on reconnect. Single source of truth for every off-phone park.
PARK_PCT = (-0.1, -0.05)


def arm_operating_points(pct_to_grbl: np.ndarray) -> np.ndarray:
    """The limits of normal motion are the four screen corners and the park."""
    targets = np.array([(0, 0), (1, 0), (1, 1), (0, 1), PARK_PCT])
    origin = pct_to_grbl[:, 2]
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = targets @ pct_to_grbl[:, :2].T
        points = offsets + origin
        # GRBL commands use three decimal places. A large saved work offset
        # can round distinct positions to one point and hide the true travel.
        if not np.allclose(points - origin, offsets, rtol=0, atol=0.0005):
            raise ValueError("Arm work origin cannot represent the calibrated movement")
    return points


def arm_span_reachable(points) -> bool:
    """Check total gantry travel independently of the chosen work origin."""
    with np.errstate(over="ignore", invalid="ignore"):
        span = np.ptp(np.asarray(points, dtype=np.float64), axis=0)
    return bool(np.all(span <= (X_TRAVEL, Y_TRAVEL)))


@dataclasses.dataclass
class ScreenTransforms:
    """Stores and applies grid calibration transforms.

    Both mappings start in normalized screenshot coordinates, from
    (0, 0) at the top left to (1, 1) at the bottom right.
      - pct_to_grbl:  2×3 affine → arm position in millimeters
      - pct_to_cam:   3×3 homography → normalized camera coordinates
    Camera pixel conversion happens at the boundary via cam_size.
    """

    pct_to_grbl: np.ndarray  # (2, 3) screen 0-1 → GRBL mm
    pct_to_cam: np.ndarray  # 3×3 homography, screen 0-1 → camera 0-1
    cam_size: tuple[int, int]  # (width, height) of camera frame in pixels

    def __init__(
        self,
        pct_to_grbl: np.ndarray,
        pct_to_cam: np.ndarray,
        cam_size: tuple[int, int] = (1920, 1080),
    ) -> None:
        self.pct_to_grbl = pct_to_grbl
        self.pct_to_cam = pct_to_cam
        self.cam_size = cam_size
        self._cam_to_pct: np.ndarray | None = None  # lazy inverse cache

    def bbox_center_pct(self, bbox: list[float]) -> tuple[float, float]:
        """Compute center of a bounding box in screen coordinates (0-1)."""
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    def swipe_end_pct(
        self, bbox: list[float], direction: str, dist: float
    ) -> tuple[float, float]:
        """Compute swipe end point from bbox center + direction + distance.

        Returns end point in screen 0-1, clamped to stay on screen.
        direction: 'up' | 'down' | 'left' | 'right' — stylus motion.
        dist: screen-fraction distance (e.g. 0.1, 0.3, 0.5).
        """
        cx, cy = self.bbox_center_pct(bbox)
        if direction == "up":
            ex, ey = cx, cy - dist
        elif direction == "down":
            ex, ey = cx, cy + dist
        elif direction == "left":
            ex, ey = cx - dist, cy
        elif direction == "right":
            ex, ey = cx + dist, cy
        else:
            raise ValueError(f"direction must be up/down/left/right, got {direction!r}")
        return (max(0.0, min(1.0, ex)), max(0.0, min(1.0, ey)))

    def pct_to_grbl_mm(self, x: float, y: float) -> tuple[float, float]:
        """Convert screen coordinate (0-1) to GRBL mm."""
        return apply_affine(self.pct_to_grbl, x, y)

    def pct_to_cam_pixel(self, x: float, y: float) -> tuple[int, int]:
        """Convert screen coordinate (0-1) to camera pixel."""
        cx, cy = apply_homography(self.pct_to_cam, x, y)
        w, h = self.cam_size
        return (int(cx * w), int(cy * h))

    def cam_to_pct(self) -> np.ndarray:
        """The inverse of Mapping B: camera 0-1 → screen 0-1.
        Cache the inverse across all four corners of every OCR box."""
        if self._cam_to_pct is None:
            self._cam_to_pct = invert_homography(self.pct_to_cam)
        return self._cam_to_pct

    def pixel_to_pct(self, px_x: int, px_y: int) -> tuple[float, float]:
        """Convert camera pixel to screen coordinate (0-1)."""
        w, h = self.cam_size
        return apply_homography(self.cam_to_pct(), px_x / w, px_y / h)

    def bbox_to_pixel_rect(
        self, bbox: list[float], *, frame_size: tuple[int, int] | None = None
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Enclose all four bbox corners in a camera pixel rectangle.

        Rotation or shear can put the extrema at any corner. Round outward
        at the live frame size, or the saved size when omitted. The image
        consumer clamps the result to its frame bounds.
        """
        left, top, right, bottom = bbox
        corners = [
            apply_homography(self.pct_to_cam, x, y)
            for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))
        ]
        xs, ys = zip(*corners, strict=True)
        if frame_size is not None:
            require_same_camera_aspect(self.cam_size, frame_size)
        w, h = frame_size or self.cam_size
        return (
            (math.floor(min(xs) * w), math.floor(min(ys) * h)),
            (math.ceil(max(xs) * w), math.ceil(max(ys) * h)),
        )
