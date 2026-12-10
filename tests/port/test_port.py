"""Tests for `physiclaw.port` — import-time dispatch.

The right backend is bound at import time based on ``sys.platform``;
the package re-exports a flat API that callers use without checking
the platform themselves.
"""

from __future__ import annotations

import sys
import threading

import pytest

from physiclaw import port as platform
from physiclaw.port.backends import darwin, linux, windows


def test_dispatch_binds_correct_backend_for_this_os() -> None:
    if sys.platform == "darwin":
        from physiclaw.port.backends import darwin as expected
    elif sys.platform == "win32":
        from physiclaw.port.backends import windows as expected
    elif sys.platform.startswith("linux"):
        from physiclaw.port.backends import linux as expected
    else:  # pragma: no cover — package import would already have raised
        return
    assert platform.ensure_camera_permission is expected.ensure_camera_permission
    assert platform.local_hostname is expected.local_hostname
    assert platform.TCP_REUSE_ADDRESS == expected.TCP_REUSE_ADDRESS
    assert platform.check_tcp_port is expected.check_tcp_port
    assert platform.open_camera_aim_app is expected.open_camera_aim_app
    assert platform.quit_camera_aim_app is expected.quit_camera_aim_app
    assert platform.open_image_files is expected.open_image_files
    assert platform.TRUST_PROXY_ENV == expected.TRUST_PROXY_ENV


def test_public_api_surface_is_exhaustive() -> None:
    # Every entry in __all__ must be defined (callable or constant).
    for name in platform.__all__:
        assert hasattr(platform, name), name


def test_all_backends_export_the_same_api() -> None:
    public = set(platform.__all__)
    for module in (darwin, linux, windows):
        missing = [n for n in public if not hasattr(module, n)]
        assert not missing, f"{module.__name__} missing {missing}"


@pytest.mark.parametrize("backend", [darwin, linux, windows])
def test_opencv_import_hint_accepts_the_public_keyword(backend) -> None:
    assert backend.opencv_import_hint(exc=ImportError("other error")) is None


@pytest.mark.parametrize("backend", [darwin, linux, windows])
def test_capture_lock_supports_the_portable_operations(backend) -> None:
    lock = backend.camera_capture_lock()
    with lock:
        assert lock.locked()
        assert not lock.acquire(blocking=False)
    assert lock.acquire(timeout=0)
    lock.release()
    assert not lock.locked()


@pytest.mark.parametrize("backend", [darwin, linux, windows])
@pytest.mark.parametrize(
    ("blocking", "timeout", "error"),
    [
        (False, 0, ValueError),
        (False, 0.1, ValueError),
        (True, -2, ValueError),
        (True, -0.5, ValueError),
        (True, float("nan"), ValueError),
        (True, float("inf"), OverflowError),
        (True, float("-inf"), OverflowError),
        (True, threading.TIMEOUT_MAX * 2, OverflowError),
    ],
)
def test_invalid_capture_lock_timeout_leaves_it_unlocked(
    backend, blocking, timeout, error
) -> None:
    lock = backend.camera_capture_lock()
    with pytest.raises(error):
        lock.acquire(blocking=blocking, timeout=timeout)
    assert not lock.locked()
    assert lock.acquire(blocking=False, timeout=-1)
    lock.release()
