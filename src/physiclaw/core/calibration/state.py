"""Calibration — the typed container for all values learned during setup.

One object, one source of truth. Each field is ``None`` until its step runs.
``complete`` flips True when every required field is filled, and
``transforms()`` returns the :class:`ScreenTransforms` used by MCP tools.

Hardware-side mutable state (``arm.MOVE_DIRECTIONS``, ``cam.rotation``)
is still set imperatively by each step, but its source of truth lives here.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from physiclaw.common import paths
from physiclaw.common.logger import write_json_atomic
from physiclaw.common.text import read_text
from physiclaw.core.calibration.transforms import (
    ScreenTransforms,
    ViewportShift,
    arm_operating_points,
    arm_span_reachable,
)
from physiclaw.core.geometry import apply_affine, validate_affine
from physiclaw.core.geometry.screen import same_camera_aspect, validate_screen_mapping

log = logging.getLogger(__name__)


ROTATION_NAMES: dict[int, str] = {
    -1: "none",
    cv2.ROTATE_90_CLOCKWISE: "90° CW",
    cv2.ROTATE_180: "180°",
    cv2.ROTATE_90_COUNTERCLOCKWISE: "90° CCW",
}

DEFAULT_ROTATION: int = cv2.ROTATE_90_COUNTERCLOCKWISE

BUNDLE_PATH = paths.calibration_bundle()

# Setup steps reread bundles. Remember only the last failure per file, never the fit.
_load_failures: dict[Path, tuple[str, int]] = {}

# Both camera formats use v1.
BUNDLE_VERSION = 1
FOCUS_CALIBRATION_VERSION = 1


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _positive_size(value: object, field: str) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(v) is not int or v <= 0 for v in value)
    ):
        raise ValueError(f"{field} must contain two positive integer dimensions")
    for dimension in value:
        _finite_number(dimension, field)
    return (value[0], value[1])


def _same_camera_mapping(current: np.ndarray, saved: np.ndarray) -> bool:
    """Compare homographies up to scale using the depth at the screen origin."""
    if current.shape != (3, 3) or current[2, 2] == 0:
        return False
    # The saved mapping already passed the screen horizon check.
    current_normalized = current / current[2, 2]
    saved_normalized = saved / saved[2, 2]
    return bool(np.allclose(current_normalized, saved_normalized, rtol=1e-14, atol=0))


def _load_mapping(payload: dict, field: str) -> np.ndarray | None:
    value = payload.get(field)
    if value is None:
        return None
    try:
        # Preserve JSON types until checked. A float cast accepts true and "1".
        raw = np.asarray(value, dtype=object)
        if any(type(item) not in (int, float) for item in raw.flat):
            raise ValueError("matrix entries must be numbers")
        mapping = raw.astype(np.float64)
        if field == "pct_to_cam":
            if mapping.shape == (2, 3):
                raise ValueError("legacy affine camera mapping — recalibrate")
            validate_screen_mapping(mapping)
        else:
            validate_affine(mapping)
    except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"invalid {field}: {exc}") from exc
    return mapping


def _load_viewport_shift(value: object) -> ViewportShift | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("viewport_shift must be an object")
    try:
        shift = ViewportShift(**value)
    except TypeError as exc:
        raise ValueError(f"invalid viewport_shift: {exc}") from exc
    _finite_number(shift.offset_x, "viewport_shift.offset_x")
    _finite_number(shift.offset_y, "viewport_shift.offset_y")
    if _finite_number(shift.dpr, "viewport_shift.dpr") <= 0:
        raise ValueError("viewport_shift.dpr must be positive")
    _positive_size(
        (shift.screenshot_width, shift.screenshot_height), "viewport_shift size"
    )
    return shift


@dataclasses.dataclass
class Calibration:
    viewport_shift: ViewportShift | None = None
    cam_rotation: int | None = None  # cv2 rotation code: -1, 0, 1, 2
    pct_to_grbl: np.ndarray | None = None  # 2×3 affine: screen 0-1 → arm mm
    pct_to_cam: np.ndarray | None = None  # 3×3 homography, normalized
    cam_size: tuple[int, int] | None = None  # (width, height) in camera pixels
    cam_index: int | None = None  # USB camera index (for warm-restart)
    screen_dimension: dict | None = None  # width, height, viewport_w/h in CSS pt
    # Absolute lens position pinned during the camera-mapping step, in
    # the driver's native units. None on rigs that can't lock (fixed-
    # focus camera, macOS without the UVC channel) or when the pin
    # didn't verify end-to-end (see `camera_map._pin_focus`) — those
    # request AF where supported. Deliberately NOT part of `complete`: a rig
    # without it is degraded, not broken.
    cam_focus: float | None = None
    validated: bool = False  # full-chain tap check passed for the current mappings
    assistive_touch_verified: bool = False

    @property
    def screenshot_size(self) -> tuple[int, int] | None:
        shift = self.viewport_shift
        return (shift.screenshot_width, shift.screenshot_height) if shift else None

    @property
    def transforms_ready(self) -> bool:
        """Cheap existence check — true iff transforms() would return non-None."""
        return (
            self.pct_to_grbl is not None
            and self.pct_to_cam is not None
            and self.cam_size is not None
        )

    @property
    def complete(self) -> bool:
        """True when every field (including pre-req ones) is set."""
        return (
            self.viewport_shift is not None
            and self.cam_rotation is not None
            and self.screen_dimension is not None
            and "viewport_width" in self.screen_dimension
            and "viewport_height" in self.screen_dimension
            and self.transforms_ready
        )

    def transforms(self) -> ScreenTransforms | None:
        """Build a ScreenTransforms if arm + camera mappings are both set."""
        # Spelled per-field (same condition as transforms_ready) so each
        # argument below is narrowed to its non-None type.
        if self.pct_to_grbl is None or self.pct_to_cam is None or self.cam_size is None:
            return None
        return ScreenTransforms(
            pct_to_grbl=self.pct_to_grbl,
            pct_to_cam=self.pct_to_cam,
            cam_size=self.cam_size,
        )

    def reconcile_cam_size(self, live_size: tuple[int, int]) -> bool:
        """Adopt the live camera's frame size when it differs from the
        calibrated one but keeps the aspect ratio (the same camera
        negotiated a different mode — e.g. the requested capture
        resolution changed between calibrations).

        ``pct_to_cam`` maps screen 0-1 to camera 0-1, so it holds across
        any same-FOV mode switch; only ``cam_size`` (the pixel boundary)
        needs updating. A camera that crops its FOV at some modes breaks
        the 0-1 mapping despite matching aspect. The warm-start target
        checks can detect that change.

        Returns True when compatible (updated in place, or already
        equal); False on an aspect mismatch — the mapping can't be
        salvaged, recalibrate. ``live_size`` is the ROTATED frame size,
        the same space ``cam_size`` was measured in.
        """
        if self.cam_size is None or tuple(live_size) == tuple(self.cam_size):
            return True
        cal_w, cal_h = self.cam_size
        live_w, live_h = live_size
        if not same_camera_aspect(self.cam_size, live_size):
            log.error(
                f"Camera aspect changed: calibrated {cal_w}x{cal_h}, "
                f"live {live_w}x{live_h} — recalibration required"
            )
            return False
        log.info(
            f"Camera resolution changed: calibrated {cal_w}x{cal_h} → "
            f"live {live_w}x{live_h} (same aspect) — cam_size rescaled"
        )
        self.cam_size = (live_w, live_h)
        return True

    def pct_to_grbl_mm(self, x: float, y: float) -> tuple[float, float] | None:
        """Convert screen pct (0-1, x=horizontal, y=vertical) to GRBL mm
        using just `pct_to_grbl`. Returns None until that affine is set
        (e.g. before arm calibration). Unlike `transforms()`, doesn't
        require the camera mapping — usable after the arm fit but before
        the camera mapping. Negative values
        and values >1 are valid (off-phone positions in the same
        coordinate frame)."""
        if self.pct_to_grbl is None:
            return None
        return apply_affine(self.pct_to_grbl, x, y)

    def summary(self) -> dict:
        """Per-step status for /api/status — one line per filled field."""
        out: dict = {}
        if self.viewport_shift is not None:
            t = self.viewport_shift
            out["viewport_shift"] = f"dpr={t.dpr}, offset=({t.offset_x}, {t.offset_y})"
        if self.cam_rotation is not None:
            out["rotation"] = ROTATION_NAMES.get(
                self.cam_rotation, str(self.cam_rotation)
            )
        if self.pct_to_grbl is not None:
            out["mapping_a"] = "OK"
        if self.pct_to_cam is not None:
            out["mapping_b"] = "OK"
        if self.cam_focus is not None:
            out["focus"] = f"pinned @ {self.cam_focus:g}"
        if self.validated and self.transforms_ready:
            out["validated"] = True
        return out

    def effective_rotation(self) -> int:
        """Rotation code for camera frame processing; falls back to DEFAULT_ROTATION."""
        return self.cam_rotation if self.cam_rotation is not None else DEFAULT_ROTATION

    # ─── Persistence ────────────────────────────────────────

    def to_dict(self) -> dict:
        """JSON-safe snapshot of this bundle. numpy arrays become nested lists."""
        if self.pct_to_cam is not None and self.pct_to_cam.shape != (3, 3):
            raise ValueError("pct_to_cam must be a 3-by-3 homography")
        return {
            "version": BUNDLE_VERSION,
            "viewport_shift": (
                dataclasses.asdict(self.viewport_shift)
                if self.viewport_shift is not None
                else None
            ),
            "cam_rotation": self.cam_rotation,
            "pct_to_grbl": (
                self.pct_to_grbl.tolist() if self.pct_to_grbl is not None else None
            ),
            "pct_to_cam": (
                self.pct_to_cam.tolist() if self.pct_to_cam is not None else None
            ),
            "cam_size": list(self.cam_size) if self.cam_size is not None else None,
            "cam_index": self.cam_index,
            "screen_dimension": self.screen_dimension,
            "cam_focus": self.cam_focus,
            "cam_focus_version": FOCUS_CALIBRATION_VERSION,
            "validated": self.validated,
            "assistive_touch_verified": self.assistive_touch_verified,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> Calibration:
        """Reconstruct from the output of to_dict().

        Populated fields must be usable before readiness checks or motion.
        Raises ``ValueError`` for malformed data or an incompatible schema.
        Unset measurements stay empty and verification must be explicit.
        """
        if not isinstance(payload, dict):
            raise ValueError("calibration bundle must be an object")
        found = payload.get("version")
        if type(found) is not int or found != BUNDLE_VERSION:
            raise ValueError(
                f"calibration bundle schema version {found} != "
                f"expected {BUNDLE_VERSION} — recalibrate"
            )
        cs = payload.get("cam_size")
        rotation = payload.get("cam_rotation")
        if rotation is not None and (
            type(rotation) is not int or rotation not in ROTATION_NAMES
        ):
            raise ValueError("cam_rotation must be -1, 0, 1 or 2")
        index = payload.get("cam_index")
        if index is not None and (type(index) is not int or index < 0):
            raise ValueError("cam_index must be a non-negative integer")
        focus = payload.get("cam_focus")
        if focus is not None and _finite_number(focus, "cam_focus") < 0:
            raise ValueError("cam_focus must be non-negative")
        focus_version = payload.get("cam_focus_version")
        if focus is not None and (
            type(focus_version) is not int or focus_version != FOCUS_CALIBRATION_VERSION
        ):
            raise ValueError("incompatible cam_focus_version — recalibrate")
        dimension = payload.get("screen_dimension")
        if dimension is not None:
            if not isinstance(dimension, dict):
                raise ValueError("screen_dimension must be an object")
            for field in (
                "width",
                "height",
                "viewport_width",
                "viewport_height",
                "dpr",
            ):
                if (
                    field in dimension
                    and _finite_number(dimension[field], f"screen_dimension.{field}")
                    <= 0
                ):
                    raise ValueError(f"screen_dimension.{field} must be positive")
        calibration = cls(
            viewport_shift=_load_viewport_shift(payload.get("viewport_shift")),
            cam_rotation=rotation,
            pct_to_grbl=_load_mapping(payload, "pct_to_grbl"),
            pct_to_cam=_load_mapping(payload, "pct_to_cam"),
            cam_size=_positive_size(cs, "cam_size") if cs is not None else None,
            cam_index=index,
            screen_dimension=dimension,
            cam_focus=focus,
        )
        verified = payload.get("validated", False)
        if type(verified) is not bool:
            raise ValueError("validated must be a boolean")
        if verified and calibration.complete:
            try:
                calibration._require_valid_geometry()
            except ValueError as exc:
                log.warning("Saved calibration requires recalibration: %s", exc)
            else:
                calibration.validated = True
        at_verified = payload.get("assistive_touch_verified", False)
        if type(at_verified) is not bool:
            raise ValueError("assistive_touch_verified must be a boolean")
        calibration.assistive_touch_verified = at_verified
        return calibration

    def save(self, path: Path = BUNDLE_PATH) -> None:
        """Write this bundle to disk as JSON — atomically (tmp + rename),
        so a kill or full disk mid-write can't truncate the previous good
        bundle and cost the operator a full re-calibration."""
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, self.to_dict())
        _load_failures.pop(path, None)
        log.info(f"Saved calibration bundle → {path}")

    def begin_validation(self) -> None:
        """Retire the previous verdict before testing these mappings again."""
        self.validated = False
        saved = Calibration.load()
        if saved is None or not saved.validated:
            return

        # Resolution and USB index may change without changing the geometry.
        current, previous = self.transforms(), saved.transforms()
        if current is None or previous is None:
            return
        if (
            self.viewport_shift == saved.viewport_shift
            and self.cam_rotation == saved.cam_rotation
            and self.cam_focus == saved.cam_focus
            and same_camera_aspect(current.cam_size, previous.cam_size)
            and np.array_equal(current.pct_to_grbl, previous.pct_to_grbl)
            and _same_camera_mapping(current.pct_to_cam, previous.pct_to_cam)
        ):
            saved.validated = False
            saved.save()

    def retire_shortcut_verification(
        self, *, new_viewport: ViewportShift | None = None
    ) -> None:
        """Invalidate the shortcut check, preserving a saved check for the new viewport."""
        self.assistive_touch_verified = False
        saved = Calibration.load()
        if (
            saved is not None
            and saved.assistive_touch_verified
            and saved.viewport_shift != new_viewport
        ):
            saved.assistive_touch_verified = False
            saved.save()

    @classmethod
    def retire_saved_geometry(cls, *, camera_index: int | None = None) -> None:
        """Withdraw saved verification before moving the arm frame or re-aiming its camera."""
        saved = cls.load()
        if saved is None or not saved.validated:
            return
        if camera_index is not None and camera_index != (saved.cam_index or 0):
            return
        saved.validated = False
        saved.save()

    def _require_valid_geometry(self) -> None:
        if not self.complete or self.pct_to_cam is None or self.pct_to_grbl is None:
            raise ValueError("Cannot validate an incomplete calibration")
        validate_screen_mapping(self.pct_to_cam)
        validate_affine(self.pct_to_grbl)
        if not arm_span_reachable(arm_operating_points(self.pct_to_grbl)):
            raise ValueError("Phone screen and park position exceed the gantry travel")

    def save_validated(self, *, assistive_touch_verified: bool) -> None:
        """Persist a verified fit before publishing its verdict to status readers."""
        self._require_valid_geometry()
        dataclasses.replace(
            self, validated=True, assistive_touch_verified=assistive_touch_verified
        ).save()
        self.validated = True
        self.assistive_touch_verified = assistive_touch_verified

    @classmethod
    def load(cls, path: Path = BUNDLE_PATH) -> Calibration | None:
        """Return the bundle at ``path``, or None if missing/unreadable."""
        content = None
        try:
            content = read_text(path)
            loaded = cls.from_dict(json.loads(content))
        except FileNotFoundError:
            loaded = None
        except (OSError, ValueError, TypeError, KeyError) as e:
            failure = (str(e), hash(content))
            if failure != _load_failures.get(path):
                _load_failures[path] = failure
                log.warning("Failed to load calibration bundle from %s: %s", path, e)
            return None
        _load_failures.pop(path, None)
        return loaded
