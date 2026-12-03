"""Tests for `physiclaw.port.backends.darwin` — macOS-specific helpers.

Tests run on every platform: subprocess and socket calls are mocked, so
we exercise the dispatch logic regardless of where the suite is run.
"""

from __future__ import annotations

import socket
import subprocess
from unittest.mock import MagicMock

import pytest

from physiclaw.port.backends import darwin

# ---------- TRUST_PROXY_ENV ----------


def test_trust_proxy_env_is_true_on_darwin() -> None:
    # macOS proxy bypass list reliably excludes localhost, so urllib /
    # httpx can trust env-derived proxy settings on loopback.
    assert darwin.TRUST_PROXY_ENV is True


# ---------- ensure_camera_permission ----------


def test_ensure_camera_permission_calls_imagesnap(mocker) -> None:
    spy = mocker.patch.object(darwin.subprocess, "run")

    darwin.ensure_camera_permission()

    spy.assert_called_once()
    args = spy.call_args.args[0]
    assert args[0] == "imagesnap"


def test_ensure_camera_permission_swallows_missing_imagesnap(mocker) -> None:
    mocker.patch.object(darwin.subprocess, "run", side_effect=FileNotFoundError)

    darwin.ensure_camera_permission()  # must not raise


def test_ensure_camera_permission_swallows_timeout(mocker) -> None:
    mocker.patch.object(
        darwin.subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(cmd="imagesnap", timeout=5),
    )

    darwin.ensure_camera_permission()  # must not raise


def test_regression_camera_permission_probe_tolerates_execution_denied(mocker) -> None:
    run = mocker.patch.object(darwin.subprocess, "run", side_effect=PermissionError)

    darwin.ensure_camera_permission()

    run.assert_called_once()


@pytest.mark.parametrize(
    "error", [PermissionError(), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")]
)
def test_regression_hostname_falls_back_after_scutil_failure(error, mocker) -> None:
    mocker.patch.object(darwin.subprocess, "run", side_effect=error)
    mocker.patch.object(socket, "gethostname", return_value="rig.local")

    hostname = darwin.local_hostname()

    assert hostname == "rig"


# ---------- local_hostname ----------


def test_local_hostname_returns_scutil_value_when_present(mocker) -> None:
    fake = MagicMock(returncode=0, stdout="My-Mac\n")
    mocker.patch.object(darwin.subprocess, "run", return_value=fake)

    assert darwin.local_hostname() == "My-Mac"


def test_local_hostname_falls_back_to_socket_when_scutil_empty(mocker) -> None:
    fake = MagicMock(returncode=0, stdout="\n")
    mocker.patch.object(darwin.subprocess, "run", return_value=fake)
    mocker.patch.object(socket, "gethostname", return_value="fallback-name")

    assert darwin.local_hostname() == "fallback-name"


def test_local_hostname_falls_back_when_scutil_missing(mocker) -> None:
    mocker.patch.object(darwin.subprocess, "run", side_effect=FileNotFoundError)
    mocker.patch.object(socket, "gethostname", return_value="other.example")

    # Strips DNS suffix.
    assert darwin.local_hostname() == "other"


def test_local_hostname_falls_back_when_scutil_times_out(mocker) -> None:
    mocker.patch.object(
        darwin.subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(cmd="scutil", timeout=1),
    )
    mocker.patch.object(socket, "gethostname", return_value="host")

    assert darwin.local_hostname() == "host"


def test_local_hostname_returns_none_when_socket_raises(mocker) -> None:
    fake = MagicMock(returncode=1, stdout="")
    mocker.patch.object(darwin.subprocess, "run", return_value=fake)
    mocker.patch.object(socket, "gethostname", side_effect=OSError)

    assert darwin.local_hostname() is None


def test_local_hostname_returns_none_when_socket_returns_empty(mocker) -> None:
    fake = MagicMock(returncode=1, stdout="")
    mocker.patch.object(darwin.subprocess, "run", return_value=fake)
    mocker.patch.object(socket, "gethostname", return_value="")

    assert darwin.local_hostname() is None


# ---------- open_camera_aim_app / quit_camera_aim_app ----------


def test_open_camera_aim_app_runs_open_photo_booth(mocker) -> None:
    spy = mocker.patch.object(darwin.subprocess, "run")

    darwin.open_camera_aim_app()

    spy.assert_called_once()
    assert spy.call_args.args[0] == ["open", "-a", "Photo Booth"]


def test_quit_camera_aim_app_runs_osascript_and_settles(mocker) -> None:
    run_spy = mocker.patch.object(darwin.subprocess, "run")
    sleep_spy = mocker.patch.object(darwin.time, "sleep")

    darwin.quit_camera_aim_app()

    run_spy.assert_called_once()
    args = run_spy.call_args.args[0]
    assert args[0] == "osascript"
    assert "Photo Booth" in args[-1]
    sleep_spy.assert_called_once_with(0.5)


# ---------- open_image_files ----------


def test_open_image_files_runs_open_with_paths(mocker) -> None:
    spy = mocker.patch.object(darwin.subprocess, "run")

    darwin.open_image_files(["/tmp/a.jpg", "/tmp/b.jpg"])

    spy.assert_called_once()
    assert spy.call_args.args[0] == ["open", "/tmp/a.jpg", "/tmp/b.jpg"]


def test_open_image_files_noop_on_empty_list(mocker) -> None:
    spy = mocker.patch.object(darwin.subprocess, "run")

    darwin.open_image_files([])

    spy.assert_not_called()


# ---------- camera exposure ----------
#
# Exposure control on macOS rides the pure-ctypes `uvc` module (IOKit ->
# USB control requests), never OpenCV. Tests pin the probe/degrade logic
# and the shared log2-seconds -> 100µs-ticks contract; the IOKit layer
# itself is always mocked so the suite runs on every platform.


class _FakeTerminal:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.auto_calls = 0
        self.manual_ticks: list[int] = []

    def set_auto(self) -> bool:
        self.auto_calls += 1
        return self.ok

    def set_manual(self, ticks: int) -> bool:
        self.manual_ticks.append(ticks)
        return self.ok


def _reset_probe(monkeypatch, channel) -> None:
    from physiclaw.port.backends import uvc

    monkeypatch.setattr(darwin, "_uvc_terminal", None)
    monkeypatch.setattr(uvc, "camera_terminal", lambda: channel)


def test_exposure_not_tunable_without_uvc_terminal(monkeypatch) -> None:
    # No UVC device / ambiguous bus / silent camera -> degrade to the old
    # firmware-AE behavior.
    _reset_probe(monkeypatch, None)

    assert darwin.camera_exposure_tunable() is False


@pytest.mark.parametrize(
    "channel, tunable",
    [(_FakeTerminal(), True), (None, False)],
    ids=["live-channel", "failed-probe"],
)
def test_probe_verdict_is_cached_either_way(monkeypatch, channel, tunable) -> None:
    from physiclaw.port.backends import uvc

    calls = 0

    def probe():
        nonlocal calls
        calls += 1
        return channel

    monkeypatch.setattr(darwin, "_uvc_terminal", None)
    monkeypatch.setattr(uvc, "camera_terminal", probe)

    assert darwin.camera_exposure_tunable() is tunable
    assert darwin.camera_exposure_tunable() is tunable
    assert calls == 1


@pytest.mark.parametrize("cached", [False, None, "live"])
def test_reconnect_discards_cached_control_interface(mocker, monkeypatch, cached):
    from physiclaw.port.backends import uvc

    old = mocker.Mock() if cached == "live" else cached
    fresh = mocker.Mock()
    monkeypatch.setattr(darwin, "_uvc_terminal", old)
    probe = mocker.patch.object(uvc, "camera_terminal", return_value=fresh)

    darwin.camera_reset_controls()

    assert darwin._uvc_terminal is None
    if cached == "live":
        old.close.assert_called_once_with()
    assert darwin._camera_terminal() is fresh
    probe.assert_called_once_with()


def test_manual_exposure_converts_log2_seconds_to_uvc_ticks(monkeypatch) -> None:
    # Same contract as linux.py: 2^e seconds in 100µs ticks, so one
    # integer step of `converge` stays one real stop.
    channel = _FakeTerminal()
    _reset_probe(monkeypatch, channel)

    darwin.camera_set_manual_exposure(MagicMock(), -6)  # 2^-6 s ≈ 15.6 ms

    assert channel.manual_ticks == [156]


def test_manual_exposure_never_sends_zero_ticks(monkeypatch) -> None:
    channel = _FakeTerminal()
    _reset_probe(monkeypatch, channel)

    darwin.camera_set_manual_exposure(MagicMock(), -20)  # 2^-20 s ≈ 1 µs

    assert channel.manual_ticks == [1]


def test_auto_exposure_delegates_to_channel(monkeypatch) -> None:
    channel = _FakeTerminal()
    _reset_probe(monkeypatch, channel)

    darwin.camera_set_auto_exposure(MagicMock())

    assert channel.auto_calls == 1


def test_exposure_setters_never_touch_the_capture_handle(monkeypatch) -> None:
    # The UVC channel is USB — AVFoundation's cap object stays untouched
    # (and when not tunable, the setters are complete no-ops).
    _reset_probe(monkeypatch, None)
    cap = MagicMock()

    darwin.camera_set_auto_exposure(cap)
    darwin.camera_set_manual_exposure(cap, -6)

    cap.set.assert_not_called()


def test_size_cap_1080p_when_exposure_not_tunable(monkeypatch) -> None:
    # No UVC channel -> high-res firmware AE can overexpose with no
    # correction lever -> stay in the sane <=1080p mode family.
    _reset_probe(monkeypatch, None)

    assert darwin.camera_size_cap() == (1920, 1080)


def test_no_size_cap_when_exposure_tunable(monkeypatch) -> None:
    _reset_probe(monkeypatch, _FakeTerminal())

    assert darwin.camera_size_cap() is None


def test_camera_backend_lets_opencv_pick() -> None:
    import cv2

    assert darwin.camera_backend() == cv2.CAP_ANY


# ---------- camera focus ----------


class _FakeFocusTerminal(_FakeTerminal):
    def __init__(
        self,
        *,
        answers: bool = True,
        ok: bool = True,
        position: int | None = 120,
    ) -> None:
        super().__init__(ok=ok)
        self.answers = answers
        self.position = position
        self.lock_calls = 0
        self.unlock_calls = 0
        self.applied: list[int] = []

    def answers_focus(self) -> bool:
        return self.answers

    def lock_focus(self) -> bool:
        self.lock_calls += 1
        return self.ok

    def unlock_focus(self) -> bool:
        self.unlock_calls += 1
        return self.ok

    def read_focus(self) -> int | None:
        return self.position

    def apply_focus(self, position: int) -> bool:
        self.applied.append(position)
        return self.ok


def test_focus_not_lockable_without_uvc_terminal(monkeypatch) -> None:
    _reset_probe(monkeypatch, None)

    assert darwin.camera_focus_lockable() is False


def test_focus_not_lockable_on_fixed_focus_camera(monkeypatch) -> None:
    # The channel is live but the camera terminal doesn't answer for its
    # focus controls — a fixed-focus camera needs no lock.
    _reset_probe(monkeypatch, _FakeFocusTerminal(answers=False))

    assert darwin.camera_focus_lockable() is False


def test_focus_lockable_with_answering_channel(monkeypatch) -> None:
    _reset_probe(monkeypatch, _FakeFocusTerminal())

    assert darwin.camera_focus_lockable() is True


def test_focus_search_uses_native_uvc_range(monkeypatch):
    channel = MagicMock()
    channel.answers_focus.return_value = True
    channel.focus_range.return_value = (0, 1023, 1)
    _reset_probe(monkeypatch, channel)

    assert darwin.camera_focus_search_range(0) == (0, 1023, 1)
    channel.focus_range.assert_called_once_with()


def test_missing_focus_control_does_not_query_a_range(monkeypatch):
    channel = MagicMock()
    channel.answers_focus.return_value = False
    _reset_probe(monkeypatch, channel)

    assert darwin.camera_focus_search_range(0) is None
    channel.focus_range.assert_not_called()


def test_lock_focus_delegates_to_channel(monkeypatch) -> None:
    channel = _FakeFocusTerminal()
    _reset_probe(monkeypatch, channel)

    assert darwin.camera_lock_focus(MagicMock()) is True
    assert channel.lock_calls == 1


def test_lock_focus_false_without_channel(monkeypatch) -> None:
    _reset_probe(monkeypatch, None)

    assert darwin.camera_lock_focus(MagicMock()) is False


def test_unlock_focus_delegates_and_survives_refusal(monkeypatch) -> None:
    channel = _FakeFocusTerminal(ok=False)
    _reset_probe(monkeypatch, channel)

    assert darwin.camera_unlock_focus(MagicMock()) is False

    assert channel.unlock_calls == 1


def test_read_focus_via_channel(monkeypatch) -> None:
    _reset_probe(monkeypatch, _FakeFocusTerminal(position=120))

    assert darwin.camera_read_focus(MagicMock()) == 120.0


def test_read_focus_none_without_channel(monkeypatch) -> None:
    _reset_probe(monkeypatch, None)

    assert darwin.camera_read_focus(MagicMock()) is None


def test_read_focus_none_on_junk_readback(monkeypatch) -> None:
    # A GET_CUR of 0 is indistinguishable from "unsupported" — treated
    # as no usable position, matching the other backends' pin guard.
    _reset_probe(monkeypatch, _FakeFocusTerminal(position=0))

    assert darwin.camera_read_focus(MagicMock()) is None


def test_apply_focus_via_channel(monkeypatch) -> None:
    channel = _FakeFocusTerminal()
    _reset_probe(monkeypatch, channel)

    assert darwin.camera_apply_focus(MagicMock(), 137.0) is True
    assert channel.applied == [137]


def test_apply_focus_false_without_channel(monkeypatch) -> None:
    _reset_probe(monkeypatch, None)

    assert darwin.camera_apply_focus(MagicMock(), 137.0) is False


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 65536.0])
def test_regression_apply_invalid_focus_does_not_touch_channel(
    value, monkeypatch
) -> None:
    channel = _FakeFocusTerminal()
    _reset_probe(monkeypatch, channel)

    ok = darwin.camera_apply_focus(MagicMock(), value)

    assert ok is False
    assert channel.applied == []


@pytest.mark.parametrize(
    ("transports", "index", "allowed"),
    [
        ([1, darwin._USB], 0, False),
        ([1, darwin._USB], 1, True),
        ([darwin._USB, darwin._USB], 0, False),
        ([darwin._USB], -1, False),
        ([], 0, False),
        ([None, darwin._USB], 1, False),
    ],
)
def test_only_the_sole_usb_capture_can_access_uvc(mocker, transports, index, allowed):
    import json

    mocker.patch.object(darwin.subprocess, "run").return_value.stdout = json.dumps(
        transports
    )
    assert darwin.camera_controls_match(index) is allowed


def test_uvc_disabled_when_capture_inventory_times_out(mocker):
    mocker.patch.object(
        darwin.subprocess, "run", side_effect=subprocess.TimeoutExpired("osascript", 3)
    )
    assert not darwin.camera_controls_match(0)
