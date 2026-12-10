"""Preview cameras for manual selection or identify one by the bridge page's corner markers."""

import logging
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING

import numpy as np

from physiclaw import port as platform
from physiclaw.common.config import CONFIG
from physiclaw.common.logger.evidence import record_event
from physiclaw.core.hardware.camera import Camera
from physiclaw.core.hardware.device import DeviceNotFound
from physiclaw.core.vision.grid_detect import detect_bridge_corners
from physiclaw.core.vision.render import watermark_index
from physiclaw.core.vision.util import encode_jpeg

if TYPE_CHECKING:
    from physiclaw.core.bridge import PageState
    from physiclaw.core.orchestration.rig import HardwareRig

log = logging.getLogger(__name__)

# Timeouts for the auto-pick wait-for-bridge gate (mirrors the
# warm-start pattern; see core/server/warm_start.py). Values come from
# `CONFIG.auto_pick.bridge_*` so operators can tune them via
# `physiclaw config edit`.
AUTO_PICK_BRIDGE_TIMEOUT = CONFIG.auto_pick.bridge_wait_timeout_seconds
AUTO_PICK_BRIDGE_SETTLE = CONFIG.auto_pick.bridge_settle_seconds


@contextmanager
def _camera_for(index: int, connected: Camera | None) -> Iterator[Camera]:
    """Reuse the connected camera if its index matches. Close only cameras opened here."""
    if connected is not None and connected.index == index:
        yield connected
    else:
        with closing(Camera(index)) as camera:
            yield camera


def camera_preview(
    index: int, watermark: bool = False, *, connected: Camera | None = None
) -> bytes:
    """Return an unrotated JPEG, optionally labeled with the camera index.

    Callers that supply a connected camera must hold the rig lock. A matching
    camera stays open after the preview.
    """
    with _camera_for(index, connected) as cam:
        frame = cam.raw_frame()
    if frame is None:
        raise RuntimeError(f"Camera {index} returned no frame")

    if watermark:
        frame = watermark_index(frame, index)
    return encode_jpeg(frame, quality=80)


def _capture_raw(idx: int, connected: Camera | None = None) -> np.ndarray | None:
    """Read one unrotated frame, or return None if the camera cannot provide one."""
    try:
        with _camera_for(idx, connected) as cam:
            return cam.raw_frame()
    except (OSError, RuntimeError) as e:
        # Missing indices are normal during enumeration; omit their tracebacks.
        log.debug(
            "Camera %s probe failed: %s",
            idx,
            e,
            exc_info=not isinstance(e, DeviceNotFound),
        )
        return None


def _auto_pick_camera_index(connected: Camera | None = None) -> int | None:
    """Try camera indices 0 through 7 and return the first that sees a bridge marker.

    The phone must be displaying the corners phase. Return None if cameras
    supply frames but none shows an intact marker. Raise DeviceNotFound if
    no camera supplies a frame.
    """
    # Other video devices can occupy the first few indices.
    captured = False
    for idx in range(8):
        record_event("camera.probe_started", camera_index=idx)
        frame = _capture_raw(idx, connected)
        if frame is None:
            record_event("camera.probe_result", camera_index=idx, status="no_frame")
            continue
        captured = True
        corners = detect_bridge_corners(frame)
        record_event(
            "camera.probe_result",
            camera_index=idx,
            corners=corners,
            status="matched" if corners is not None else "markers_missing",
        )
        if corners is None:
            log.info(f"  cam {idx}: corners not detected")
            continue
        log.info(f"Auto-picked camera {idx} — all four RGBM corners detected")
        return idx
    if not captured:
        raise DeviceNotFound(
            "auto-pick could not capture a frame from any camera (indices 0–7). "
            f"Check the USB connection; {platform.camera_denied_hint()}."
        )
    return None


def resolve_auto_index(rig: "HardwareRig", phone: "PageState") -> int:
    """Show corner markers on an actively polling phone and return a matching camera index.

    The caller holds the rig lock so the scan can reuse an open camera. Restore
    the phone to bridge mode after the scan, including when no camera matches.
    """
    rig.assert_locked()
    bridge = rig.require_bridge()
    if not bridge.wait_for_connection(
        AUTO_PICK_BRIDGE_TIMEOUT, AUTO_PICK_BRIDGE_SETTLE
    ):
        raise RuntimeError(
            f"auto-pick: /bridge page not polling within "
            f"{AUTO_PICK_BRIDGE_TIMEOUT}s — open or refresh /bridge "
            f"on the phone, then retry."
        )
    phone.set_mode("calibrate", phase="corners")
    try:
        time.sleep(0.5)  # give bridge.html time to render the corners
        picked = _auto_pick_camera_index(rig.cam)
    finally:
        phone.set_mode("bridge")
    if picked is None:
        raise RuntimeError(
            "auto-pick found no camera with all four RGBM corners; "
            "is /bridge open on the phone? Pass an explicit index to fall back."
        )
    return picked
