"""Implement macOS camera controls, permissions, and desktop helpers for the portable
device API.
"""

import json
import logging
import socket
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Literal, TextIO

from physiclaw.port.backends.exposure_units import ticks_from_log2_seconds
from physiclaw.port.capture import CaptureMutex, CaptureProperties, valid_focus_position

if TYPE_CHECKING:
    from physiclaw.port.backends.uvc import CameraTerminal

log = logging.getLogger(__name__)

# urllib's ProxyHandler / httpx's `trust_env` consult the system proxy
# config for loopback HTTP. macOS exposes its bypass list (which usually
# includes 127.0.0.1, localhost, *.local) via getproxies_macosx_sysconf,
# and urllib/httpx honor it — but an env HTTP_PROXY OVERRIDES the system
# config, so trusting env is only safe because `normalize_proxy_env()`
# (common/proxy.py) pins loopback into NO_PROXY first.
TRUST_PROXY_ENV = True
TCP_REUSE_ADDRESS = True


def check_tcp_port(port: int) -> None:
    """Reject an existing listener before a reusable TCP bind.

    macOS can allow wildcard/specific SO_REUSEADDR listeners to coexist.
    The caller still binds afterward to reserve the port.
    """
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            raise OSError(f"port {port} is already in use")
    except ConnectionRefusedError:
        pass


def enable_terminal_color(stream: TextIO | None) -> bool:
    """POSIX terminal capability; TTY/environment checks live in terminal.py."""
    return True


def ensure_camera_permission() -> None:
    """Trigger the macOS camera permission dialog via ``imagesnap``.

    OpenCV's AVFoundation backend won't surface the prompt itself, so the
    first ``cv2.VideoCapture.read()`` silently returns blank frames until
    the user grants access. ``imagesnap`` forces TCC to prompt. No-ops if
    imagesnap isn't installed or hangs.
    """
    try:
        subprocess.run(
            ["imagesnap", "-w", "0", "/dev/null"],
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def local_hostname() -> str | None:
    """Return the short hostname suitable for ``<name>.local`` mDNS, or None.

    Prefers ``scutil --get LocalHostName`` (the user-editable Bonjour name);
    falls back to ``socket.gethostname()`` stripped of any DNS suffix.
    """
    try:
        result = subprocess.run(
            ["scutil", "--get", "LocalHostName"],
            capture_output=True,
            text=True,
            timeout=1,
        )
        if result.returncode == 0:
            name = result.stdout.strip()
            if name:
                return name
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        pass

    try:
        return socket.gethostname().split(".")[0] or None
    except Exception:
        return None


def open_camera_aim_app() -> None:
    """Open Photo Booth so the user can position the phone under the camera."""
    subprocess.run(["open", "-a", "Photo Booth"])


def quit_camera_aim_app() -> None:
    """Quit Photo Booth so AVFoundation releases the camera.

    Without the quit + 0.5s settle, the next ``Camera(...)`` open hits a
    still-exclusive AVCaptureSession and surfaces as "Camera not connected"
    downstream. Graceful AppleScript quit (not ``killall``) so macOS tears
    the session down cleanly.
    """
    subprocess.run(
        ["osascript", "-e", 'tell application "Photo Booth" to quit'],
        capture_output=True,
    )
    time.sleep(0.5)


def open_image_files(paths: list[str]) -> None:
    """Open one or more image files in the user's default viewer (Preview)."""
    if not paths:
        return
    subprocess.run(["open", *paths])


# OpenCV ignores exposure settings on macOS, and Apple's manual controls
# exclude external webcams. Probe UVC through IOKit to correct overexposure at
# high resolutions. Leave firmware control untouched if the device is
# ambiguous or unresponsive.

# Probe result cache: None = not probed yet, False = unavailable this
# capture, else the live CameraTerminal. Reconnect discards this verdict
# and its IOKit interface so controls follow the new device instance.
_uvc_terminal: "CameraTerminal | Literal[False] | None" = None
_uvc_lock = threading.Lock()


# Mirror OpenCV cap_avfoundation_mac.mm: video + muxed, sorted by uniqueID.
# Return only transport types. Never include camera identifiers in diagnostics.
_CAMERA_TRANSPORTS = """
ObjC.import('AVFoundation');
var device = $.NSClassFromString("AVCaptureDevice");
var cameras = device.devicesWithMediaType($.AVMediaTypeVideo)
    .arrayByAddingObjectsFromArray(device.devicesWithMediaType($.AVMediaTypeMuxed));
var found = [];
for (var i = 0; i < cameras.count; i++) found.push(cameras.objectAtIndex(i));
found.sort(function(a, b) { return a.uniqueID.compare(b.uniqueID); });
JSON.stringify(found.map(function(camera) { return camera.transportType; }));
"""
_USB = int.from_bytes(b"usb ", "big")  # kIOAudioDeviceTransportTypeUSB


def camera_controls_match(index: int) -> bool:
    """Allow the single IOKit UVC channel only for the sole USB capture."""
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", _CAMERA_TRANSPORTS],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        transports = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError):
        log.debug("Could not match AVFoundation capture to USB", exc_info=True)
        return False
    return (
        isinstance(transports, list)
        and all(type(t) is int for t in transports)
        and 0 <= index < len(transports)
        and transports[index] == _USB
        and transports.count(_USB) == 1
    )


def camera_reset_controls() -> None:
    """Drop the cached UVC interface before rebuilding the capture stream."""
    global _uvc_terminal
    with _uvc_lock:
        channel, _uvc_terminal = _uvc_terminal, None
        if channel:
            channel.close()


def camera_capture_lock(
    *, timeout_error: type[Exception] = TimeoutError
) -> CaptureMutex:
    """Retain the existing AVFoundation capture mutex."""
    return threading.Lock()


def camera_focus_search_range(index: int) -> tuple[int, int, int] | None:
    """Query the unambiguously matched UVC terminal's manual focus range."""
    channel = _camera_terminal()
    return channel.focus_range() if channel and channel.answers_focus() else None


def _camera_terminal() -> "CameraTerminal | None":
    global _uvc_terminal
    with _uvc_lock:
        if _uvc_terminal is None:
            from physiclaw.port.backends import uvc

            _uvc_terminal = uvc.camera_terminal() or False
            if _uvc_terminal:
                log.info("UVC camera-terminal control live (IOKit, in-process)")
        return _uvc_terminal or None


def camera_exposure_tunable() -> bool:
    """Whether UVC exposure control is live (cached until capture resets).

    True only when exactly one UVC device is on the bus and it answers
    for its exposure controls — see `uvc.camera_terminal` for why the
    single-device rule exists. (Built-in FaceTime/Continuity cameras are
    not UVC and don't count.)"""
    return _camera_terminal() is not None


def camera_size_cap() -> tuple[int, int] | None:
    """Largest safe capture request, or None for no cap.

    Without a live UVC channel, high-resolution modes are dangerous on
    macOS: some cameras' firmware AE stretches shutter there — frames
    ~2× too bright at a fraction of the advertised fps — and with
    AVFoundation exposing no exposure API there is nothing to correct
    it with. The same cameras' ≤1080p modes meter sanely, and 1080p is
    the pre-4K default the vision quality thresholds were calibrated
    on. With a live channel there is no cap: `exposure.converge` can
    pull any mode back into band."""
    return None if camera_exposure_tunable() else (1920, 1080)


def camera_backend() -> int:
    """Capture backend for cv2.VideoCapture: let OpenCV pick (AVFoundation)."""
    import cv2

    return cv2.CAP_ANY


def camera_set_auto_exposure(cap: CaptureProperties) -> None:
    """Hand exposure back to the camera firmware, via UVC (`cap` unused —
    the control channel is USB, not the capture session; it takes effect
    mid-stream). No-op when the probe found no usable UVC channel —
    firmware AE was already in charge."""
    channel = _camera_terminal()
    if channel is None:
        return
    if not channel.set_auto():
        log.warning("UVC: could not set auto-exposure mode")


def camera_set_manual_exposure(cap: CaptureProperties, exposure: int) -> None:
    """Request a fixed exposure in log2 seconds through the camera's USB control channel.

    An unavailable channel leaves exposure unchanged. A rejected write is logged.
    """
    channel = _camera_terminal()
    if channel is None:
        return
    ticks = ticks_from_log2_seconds(exposure)
    if not channel.set_manual(ticks):
        log.warning("UVC: could not set exposure-time-abs=%d", ticks)


def camera_focus_lockable() -> bool:
    """Whether the lens can be frozen on this rig: needs the live UVC
    channel (AVFoundation exposes no focus API, same story as exposure)
    AND a camera terminal that answers for its focus controls —
    fixed-focus cameras don't, and need no lock."""
    channel = _camera_terminal()
    return channel is not None and channel.answers_focus()


def camera_lock_focus(cap: CaptureProperties) -> bool:
    """Freeze autofocus at its current position via UVC (`cap` unused —
    the control channel is USB, it takes effect mid-stream). Returns
    whether the freeze was accepted; the caller verifies by measured
    sharpness, never by this return alone."""
    channel = _camera_terminal()
    return channel is not None and channel.lock_focus()


def camera_unlock_focus(cap: CaptureProperties) -> bool:
    """Hand the lens back to continuous autofocus via UVC."""
    channel = _camera_terminal()
    if channel is None:
        return False
    if not channel.unlock_focus():
        log.warning("UVC: could not re-enable autofocus")
        return False
    return True


def camera_read_focus(cap: CaptureProperties) -> float | None:
    """Current absolute focus position via UVC (`cap` unused). None when
    the channel is absent or the readback is unusable; this UVC path
    conservatively treats non-positive readbacks as unusable."""
    channel = _camera_terminal()
    if channel is None:
        return None
    cur = channel.read_focus()
    return float(cur) if cur is not None and cur > 0 else None


def camera_apply_focus(cap: CaptureProperties, value: float) -> bool:
    """Drive the lens to a caller-supplied absolute position via UVC
    (`cap` unused)."""
    if not valid_focus_position(value, 0xFFFF):
        return False
    channel = _camera_terminal()
    return channel is not None and channel.apply_focus(int(value))


# ─── doctor diagnostics ─────────────────────────────────────


def camera_denied_hint() -> str:
    """Guidance when a camera opens but yields no frame, or none are detected."""
    return (
        "likely denied Camera permission — System Settings → "
        "Privacy & Security → Camera"
    )


def camera_aim_hint() -> str | None:
    """No extra instruction needed — ``open_camera_aim_app`` reliably launches
    Photo Booth on macOS."""
    return None


def opencv_import_hint(exc: ImportError) -> str | None:
    """The macOS OpenCV wheel is self-contained — no system-lib remediation."""
    return None


def hardware_permission_hints() -> list[str]:
    """macOS gates camera access via TCC prompts, not Unix groups — nothing to
    advise here (``ensure_camera_permission`` triggers the prompt)."""
    return []
