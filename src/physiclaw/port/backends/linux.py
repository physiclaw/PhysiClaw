"""Linux implementations of platform-specific helpers.

Imported by ``physiclaw.port`` on linux only. Callers should
never import this module directly — go through ``physiclaw.port``.

The browser setup wizard (``/setup-hardware``) drives Linux entirely over
HTTP and needs none of the GUI helpers below — only ``ensure_camera_permission``
(a no-op here) is on its hot path. ``open_camera_aim_app`` / ``quit_camera_aim_app``
/ ``open_image_files`` are conveniences for the terminal ``physiclaw setup
hardware`` flow and degrade gracefully when no desktop app is available.
"""

import glob
import importlib
import logging
import math
import os
import shutil
import socket
import subprocess
import time
from types import ModuleType
from typing import TextIO

log = logging.getLogger(__name__)

# Keep pure backend helpers importable by cross-platform unit tests.
grp: ModuleType | None
try:
    grp = importlib.import_module("grp")
except ModuleNotFoundError:
    grp = None

# urllib/httpx read proxy config from env vars on Linux and honor `no_proxy`
# for loopback — which is only guaranteed because `normalize_proxy_env()`
# (common/proxy.py) pins loopback into NO_PROXY first; users rarely set it.
TRUST_PROXY_ENV = True
TCP_REUSE_ADDRESS = True


def check_tcp_port(port: int) -> None:
    """No preflight needed: bind rejects existing TCP listeners."""


def enable_terminal_color(stream: TextIO | None) -> bool:
    """POSIX terminal capability; TTY/environment checks live in terminal.py."""
    return True


# Webcam viewers tried in preference order. GNOME Snapshot superseded Cheese
# as the default in Ubuntu 24.04 / Fedora Workstation; guvcview is the common
# non-GNOME fallback. Used only by the CLI aim step — best-effort.
_AIM_APPS = ("snapshot", "cheese", "guvcview")
_aim_viewer: subprocess.Popen[bytes] | None = None


def ensure_camera_permission() -> None:
    """No-op on Linux.

    V4L2 has no interactive permission prompt — access to ``/dev/video*`` is
    governed by ``video`` group membership. ``doctor`` detects a non-member
    and advises ``sudo usermod -aG video $USER``.
    """


def local_hostname() -> str | None:
    """Return the short hostname suitable for ``<name>.local`` mDNS, or None.

    Linux has no separate Bonjour ``LocalHostName`` concept; Avahi publishes
    ``socket.gethostname()`` as-is.
    """
    try:
        return socket.gethostname().split(".")[0] or None
    except Exception:
        return None


def open_camera_aim_app() -> None:
    """Launch a webcam viewer so the user can position the phone.

    Best-effort: tries Snapshot → Cheese → guvcview and launches the first
    one installed. No-ops if none is present — the CLI step prints a manual
    instruction and still waits for the user.
    """
    global _aim_viewer
    if _aim_viewer is not None and _aim_viewer.poll() is None:
        return
    for app in _AIM_APPS:
        if shutil.which(app):
            try:
                _aim_viewer = subprocess.Popen(
                    [app], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            except OSError:
                continue
            return


def quit_camera_aim_app() -> None:
    """Close the viewer launched by this process and let V4L2 settle."""
    global _aim_viewer
    viewer, _aim_viewer = _aim_viewer, None
    if viewer is not None and viewer.poll() is None:
        try:
            viewer.terminate()
            viewer.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
    time.sleep(0.5)


def open_image_files(paths: list[str]) -> None:
    """Open one or more image files in the user's default viewer via xdg-open."""
    for p in paths:
        try:
            subprocess.run(["xdg-open", p], capture_output=True)
        except OSError:
            pass


# ─── camera exposure ────────────────────────────────────────
#
# cv2 is imported lazily inside each function: the doctor CLI imports this
# package on its cv2-import-failure path, so a top-level import would mask
# the very error it reports.


def camera_exposure_tunable() -> bool:
    """V4L2 honors the exposure properties — always tunable."""
    return True


def camera_size_cap() -> tuple[int, int] | None:
    """No cap — exposure is always tunable here, so any capture mode a
    bad firmware AE picks can be corrected by `exposure.converge`."""
    return None


def camera_backend() -> int:
    """Capture backend for cv2.VideoCapture: explicit V4L2.

    The exposure setters below encode raw V4L2 menu values — pinning the
    backend makes that invariant real instead of hoping OpenCV doesn't
    pick GStreamer (symmetric with windows.py pinning DirectShow)."""
    import cv2

    return cv2.CAP_V4L2


def camera_controls_match(index: int) -> bool:
    """These controls operate on the capture handle itself."""
    return True


def camera_reset_controls() -> None:
    """No separately cached control channel to clear."""


def camera_capture_lock(*, timeout_error=TimeoutError):
    """Keep V4L2's continuous reader from starving queued device controls."""
    from physiclaw.port.backends.v4l2 import CaptureLock

    return CaptureLock(timeout_error=timeout_error)


def camera_focus_search_range(index: int) -> tuple[int, int, int] | None:
    """V4L2 may report a cached MF register during AF; calibrate by pixels."""
    from physiclaw.port.backends.v4l2 import focus_range

    return focus_range(index)


def camera_set_auto_exposure(cap) -> None:
    """Ask the driver for auto-exposure.

    Modern OpenCV 4.x V4L2 passes raw menu values: 3 =
    V4L2_EXPOSURE_APERTURE_PRIORITY (the usual UVC "auto"), 1 = manual.
    Verify exposure using measured frame brightness."""
    import cv2

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)


def camera_set_manual_exposure(cap, exposure: int) -> None:
    """Hold a fixed exposure. `exposure` arrives on the shared
    log2-seconds scale; V4L2's EXPOSURE control wants the UVC 100µs
    ticks, converted by `uvc.ticks_from_log2_seconds` (shared with
    darwin.py). (Passing the raw negative through — the old behavior —
    got clamped by the driver, which the luma stall check read as
    "driver ignores or clamps exposure writes", reverting every tune to
    blown-out auto.) Tick ranges vary per device; out-of-range values
    are the driver's to clamp — and the frame interval caps exposure
    too, so a driver holding 30fps silently clamps writes past ~333
    ticks (the stall check reads either case as "no effect")."""
    import cv2

    from physiclaw.port.backends import uvc

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.set(cv2.CAP_PROP_EXPOSURE, uvc.ticks_from_log2_seconds(exposure))


def camera_focus_lockable() -> bool:
    """V4L2 exposes V4L2_CID_FOCUS_AUTO / FOCUS_ABSOLUTE through the
    CAP_PROP_AUTOFOCUS / CAP_PROP_FOCUS properties — the lock is always
    worth ATTEMPTING. Whether this camera honors it is judged at lock
    time: the set() return, then (as always) measured sharpness."""
    return True


def camera_lock_focus(cap) -> bool:
    """Disable AF without moving the lens to a stale manual-focus register.

    UGREEN reports the last MF write even when AF has moved the physical lens.
    Reapplying that register destroys focus. Calibration verifies the frozen
    pixels separately and searches MF positions when a replayable pin is needed.
    """
    import cv2

    return bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 0))


def camera_unlock_focus(cap) -> bool:
    """Request continuous AF and report whether the driver confirms it."""
    import cv2

    restored = (
        bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 1))
        and cap.get(cv2.CAP_PROP_AUTOFOCUS) == 1
    )
    if not restored:
        log.warning(
            "V4L2: could not re-enable autofocus; lens state is unknown",
            extra={
                "console_message": "Camera could not re-enable autofocus — lens state is unknown"
            },
        )
    return restored


def camera_read_focus(cap) -> float | None:
    """Manual-focus register, including zero; not the lens position during AF.

    OpenCV's V4L2 backend returns -1 for a failed/unsupported control read
    (cap_v4l.cpp, getProperty), unlike VideoCapture's generic zero fallback.
    """
    import cv2

    cur = cap.get(cv2.CAP_PROP_FOCUS)
    return cur if math.isfinite(cur) and cur >= 0 else None


def camera_apply_focus(cap, value: float) -> bool:
    """Drive the lens to a caller-supplied absolute position. AF off
    FIRST — the kernel defines manual focus writes as
    undefined/ignored while FOCUS_AUTO is on."""
    import cv2

    if not math.isfinite(value) or not 0 <= value <= 2**31 - 1 or int(value) != value:
        return False
    if not cap.set(cv2.CAP_PROP_AUTOFOCUS, 0) or cap.get(cv2.CAP_PROP_AUTOFOCUS) != 0:
        return False
    if not cap.set(cv2.CAP_PROP_FOCUS, value):
        return False
    # V4L2 can accept S_CTRL while clamping/rounding it. Never remember a
    # requested position different from the accepted register or a live AF mode.
    return camera_read_focus(cap) == value and cap.get(cv2.CAP_PROP_AUTOFOCUS) == 0


# ─── doctor diagnostics ─────────────────────────────────────


def camera_denied_hint() -> str:
    """Guidance when a camera opens but yields no frame, or none are detected."""
    return (
        "no access to /dev/video* — add yourself to the 'video' group: "
        "sudo usermod -aG video $USER (then log out and back in)"
    )


def camera_aim_hint() -> str | None:
    """The aim-app launch is best-effort on Linux; tell the user to open their
    own viewer if none popped up."""
    return "If no camera app opened, open one (e.g. Snapshot or Cheese) to aim."


def opencv_import_hint(exc: ImportError) -> str | None:
    """Actionable remediation when ``import cv2`` fails, else None.

    The manylinux OpenCV wheel can't load without libGL/glib on a minimal
    Linux; turn that cryptic ImportError into an apt/dnf line. (PhysiClaw uses
    no cv2 GUI — these are pure load-time libs.)
    """
    if "libGL" not in str(exc):
        return None
    return (
        "\n    Install the system libs:\n"
        "      sudo apt install libgl1 libglib2.0-0   # Debian/Ubuntu\n"
        "      sudo dnf install mesa-libGL glib2        # Fedora/RHEL"
    )


def _in_group(name: str) -> bool:
    """True if the current user belongs to group ``name``. False if the group
    doesn't exist on this distro."""
    try:
        if grp is None:
            return False
        gid = grp.getgrnam(name).gr_gid
    except KeyError:
        return False
    return gid == getattr(os, "getegid")() or gid in getattr(os, "getgroups")()


def hardware_permission_hints() -> list[str]:
    """Warn when device nodes exist but the user lacks the group that grants
    access — the common Linux "permission denied" cause for camera/serial."""
    hints: list[str] = []
    if glob.glob("/dev/video*") and not _in_group("video"):
        hints.append(
            "camera: you're not in the 'video' group — /dev/video* access is "
            "denied.\n    sudo usermod -aG video $USER   (then log out and back in)"
        )
    serial_nodes = glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
    # dialout on Debian/Ubuntu, uucp on Arch — flag whichever exists.
    serial_group = next((g for g in ("dialout", "uucp") if _group_exists(g)), None)
    if serial_nodes and serial_group and not _in_group(serial_group):
        hints.append(
            f"serial: you're not in the '{serial_group}' group — arm access is "
            f"denied.\n    sudo usermod -aG {serial_group} $USER   "
            "(then log out and back in)"
        )
    return hints


def _group_exists(name: str) -> bool:
    try:
        if grp is None:
            return False
        grp.getgrnam(name)
        return True
    except KeyError:
        return False
