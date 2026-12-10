"""Save optional camera frames, screenshots, and tool-call records under the data
directory.

Each writer checks its own environment flag before creating files.
"""

import logging
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from physiclaw.common import paths
from physiclaw.common.image import write_image
from physiclaw.common.text import write_text

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + "_" + secrets.token_hex(6)


def _mkdir(d: Path) -> Path:
    # Unconditional: `physiclaw clear` may rmtree these dirs while a
    # server is live, and promises they're recreated on the next save.
    d.mkdir(parents=True, exist_ok=True)
    return d


# The view-producing tool being dumped: "peek", "screenshot", or any
# gesture name — every gesture attaches a fused post-action view now.
ToolKind = str


def save_tool_call(
    kind: ToolKind, listing: str | None, jpeg: bytes | None = None
) -> None:
    if not os.environ.get("PHYSICLAW_SAVE_TOOL_CALLS"):
        return
    try:
        d = _mkdir(paths.tool_calls_dir())
        stamp = _stamp()
        if listing is not None:
            write_text(d / f"{stamp}_{kind}.txt", listing)
        if jpeg is not None:
            (d / f"{stamp}_{kind}.jpg").write_bytes(jpeg)
    except (OSError, UnicodeError):
        log.warning("tool-call dump failed", exc_info=True)


def save_snapshot(frame: "np.ndarray") -> None:
    if not os.environ.get("PHYSICLAW_SAVE_SNAPSHOTS"):
        return
    _save_frame(paths.snapshots_dir(), frame)


def save_screenshot(data: bytes) -> None:
    if not os.environ.get("PHYSICLAW_SAVE_SCREENSHOTS"):
        return
    try:
        d = _mkdir(paths.screenshots_dir())
        (d / f"{_stamp()}.jpg").write_bytes(data)
    except OSError:
        log.warning("screenshot dump failed", exc_info=True)


def save_raw_camera(frame: "np.ndarray") -> None:
    if not os.environ.get("PHYSICLAW_SAVE_RAW_CAMERA"):
        return
    _save_frame(paths.raw_camera_dir(), frame)


def _save_frame(directory: Path, frame: "np.ndarray") -> None:
    import cv2

    try:
        d = _mkdir(directory)
        write_image(d / f"{_stamp()}.jpg", frame)
    except (OSError, cv2.error):
        log.warning("camera dump failed", exc_info=True)
