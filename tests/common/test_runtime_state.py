"""Tests for `physiclaw.common.runtime_state` — server pid/host/port file.

The autouse `physiclaw_home` fixture handles per-test home isolation,
so `paths.runtime_state_file()` lands under tmp_path automatically.

`_pid_alive` is private but its branches (ProcessLookupError,
PermissionError, OSError, success) are observable through `read_live`,
so tests drive it via `mocker.patch("os.kill", side_effect=…)`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from physiclaw.common import paths, runtime_state
from physiclaw.port import processes
from physiclaw.port.backends import posix, windows
from physiclaw.port.locks import exclusive_file_lock

# ---------- write ----------


def test_write_creates_file_with_required_fields(physiclaw_home: Path) -> None:
    runtime_state.write("127.0.0.1", 8048)

    path = paths.runtime_state_file()
    state = json.loads(path.read_text(encoding="utf-8"))
    assert state["pid"] == os.getpid()
    assert state["host"] == "127.0.0.1"
    assert state["port"] == 8048
    assert state["model_ref"] is None
    assert state["model_source"] is None
    assert state["model_error"] is None
    assert state["no_runtime"] is False
    assert isinstance(state["started_at"], float)


def test_write_records_started_at_from_clock(physiclaw_home: Path, monkeypatch) -> None:
    monkeypatch.setattr(runtime_state, "time", SimpleNamespace(time=lambda: 1234.5))
    runtime_state.write("h", 1)

    state = json.loads(paths.runtime_state_file().read_text(encoding="utf-8"))
    assert state["started_at"] == 1234.5


def test_standalone_service_identity_is_removed_on_main_server_start():
    runtime_state.write(
        "127.0.0.1", 8048, no_runtime=True, service="test-assistive-touch"
    )
    assert runtime_state.read_live()["service"] == "test-assistive-touch"
    runtime_state.write("127.0.0.1", 8048)
    assert "service" not in runtime_state.read_live()


def test_write_records_model_ref_and_source_when_supplied(
    physiclaw_home: Path,
) -> None:
    runtime_state.write(
        "h", 1, model_ref="anthropic/claude-opus-4-7", model_source="config"
    )

    state = json.loads(paths.runtime_state_file().read_text(encoding="utf-8"))
    assert state["model_ref"] == "anthropic/claude-opus-4-7"
    assert state["model_source"] == "config"


def test_write_creates_parent_directory_when_missing(
    physiclaw_home: Path,
) -> None:
    # Per-test home doesn't have the `run/` subdir yet.
    assert not paths.runtime_state_file().parent.exists()

    runtime_state.write("h", 1)

    assert paths.runtime_state_file().is_file()


def test_write_creates_intermediate_parents_when_deep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, physiclaw_home: Path
) -> None:
    # `parents=True` is required because the deep parent chain doesn't
    # exist yet — `parents=False` would FileNotFoundError on the first
    # missing dir.
    deep = tmp_path / "a" / "b" / "c" / "server.json"
    monkeypatch.setattr(paths, "runtime_state_file", lambda: deep)

    runtime_state.write("h", 1)

    assert deep.is_file()


def test_write_overwrites_prior_file(physiclaw_home: Path) -> None:
    runtime_state.write("first", 1111)

    runtime_state.write("second", 2222)

    state = json.loads(paths.runtime_state_file().read_text(encoding="utf-8"))
    assert state["host"] == "second"
    assert state["port"] == 2222


# ---------- clear ----------


def test_clear_removes_file_when_pid_matches_current_process(
    physiclaw_home: Path,
) -> None:
    runtime_state.write("h", 1)

    runtime_state.clear()

    assert not paths.runtime_state_file().exists()


def test_clear_refuses_to_remove_file_owned_by_other_pid(
    physiclaw_home: Path,
) -> None:
    # Stand-in for a stale file from a different process.
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pid": os.getpid() + 1, "host": "h", "port": 1}), encoding="utf-8"
    )

    runtime_state.clear()

    assert path.exists()


def test_clear_silently_passes_when_file_missing(physiclaw_home: Path) -> None:
    # No file at all — `read_text` raises FileNotFoundError, swallowed.
    runtime_state.clear()  # must not raise


def test_clear_silently_passes_on_malformed_json(physiclaw_home: Path) -> None:
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    runtime_state.clear()  # JSONDecodeError swallowed

    # File remains because we never reached the unlink branch.
    assert path.exists()


def test_clear_silently_passes_when_file_disappears_before_unlink(
    physiclaw_home: Path, mocker
) -> None:
    # Race: file exists when read_text runs, gone by the time unlink does.
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pid": os.getpid(), "host": "h", "port": 1}), encoding="utf-8"
    )

    mocker.patch.object(Path, "unlink", side_effect=FileNotFoundError)

    runtime_state.clear()  # must not raise


# ---------- read_live ----------


def test_pid_alive_calls_os_kill_with_signal_zero(physiclaw_home: Path, mocker) -> None:
    # Run BEFORE any test that calls real `os.kill` — the mutated form
    # `os.kill(pid, 1)` would deliver SIGHUP to the pytest process and
    # crash the test runner before this assertion gets a chance to fail.
    # Pytest runs tests in file order; keep this first in the read_live
    # section so the mutation is detected via mock-arg inspection,
    # never via real signal delivery.
    mocker.patch.object(processes, "_native", posix)
    runtime_state.write("h", 1)
    kill = mocker.patch("os.kill")

    runtime_state.read_live()

    kill.assert_called_once_with(os.getpid(), 0)


def test_read_live_returns_state_dict_when_pid_is_alive(
    physiclaw_home: Path,
) -> None:
    runtime_state.write("h", 8048, model_ref="x/y")

    state = runtime_state.read_live()

    assert state is not None
    assert state["host"] == "h"
    assert state["port"] == 8048
    assert state["model_ref"] == "x/y"


def test_read_live_returns_none_when_file_missing(physiclaw_home: Path) -> None:
    assert runtime_state.read_live() is None


def test_read_live_returns_none_on_malformed_json(physiclaw_home: Path) -> None:
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    assert runtime_state.read_live() is None


def test_read_live_returns_none_when_read_text_raises_oserror(
    physiclaw_home: Path, mocker
) -> None:
    runtime_state.write("h", 1)

    mocker.patch.object(Path, "read_text", side_effect=OSError("permission denied"))

    assert runtime_state.read_live() is None


@pytest.mark.parametrize("bad_pid", ["string", None, 1.5, [42]])
def test_read_live_returns_none_when_pid_field_is_not_int(
    physiclaw_home: Path, bad_pid: object
) -> None:
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pid": bad_pid, "host": "h", "port": 1}), encoding="utf-8"
    )

    assert runtime_state.read_live() is None


def test_read_live_returns_none_when_pid_lookup_raises_process_lookup_error(
    physiclaw_home: Path, mocker
) -> None:
    mocker.patch.object(processes, "_native", posix)
    runtime_state.write("h", 1)

    mocker.patch("os.kill", side_effect=ProcessLookupError)

    assert runtime_state.read_live() is None


def test_read_live_returns_state_when_pid_owned_by_other_user(
    physiclaw_home: Path, mocker
) -> None:
    # _pid_alive treats PermissionError as "exists, owned by another user"
    # — the process is alive, just not visible-as-killable to us.
    runtime_state.write("h", 1)

    mocker.patch("os.kill", side_effect=PermissionError)

    state = runtime_state.read_live()
    assert state is not None
    assert state["host"] == "h"


def test_read_live_returns_none_when_pid_lookup_raises_oserror(
    physiclaw_home: Path, mocker
) -> None:
    # Generic OSError (e.g. EINVAL) — falls through to "not alive".
    mocker.patch.object(processes, "_native", posix)
    runtime_state.write("h", 1)

    mocker.patch("os.kill", side_effect=OSError("EINVAL"))

    assert runtime_state.read_live() is None


# ---------- request_shutdown ----------


def test_request_shutdown_only_addresses_the_published_launch(mocker) -> None:
    mocker.patch.object(processes, "_native", posix)
    kill = mocker.patch.object(runtime_state.os, "kill")
    runtime_state.write("localhost", 8048)
    live = runtime_state.read_live()

    assert runtime_state.request_shutdown(live)
    assert runtime_state.shutdown_requested()
    runtime_state.write("localhost", 8048)

    assert not runtime_state.shutdown_requested()
    assert not runtime_state.request_shutdown(live)
    assert all(call.args == (os.getpid(), 0) for call in kill.call_args_list)


def test_reused_live_pid_with_free_service_lock_is_stale(mocker):
    metadata = {"instance_id": "a" * 32}
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"pid": 4242, "host": "localhost", "port": 8048, **metadata}
    path.write_text(json.dumps(state), encoding="utf-8")
    mocker.patch.object(processes, "_native", posix)
    kill = mocker.patch("os.kill")

    assert runtime_state.read_live() is None
    assert not runtime_state.request_shutdown()
    assert kill.call_args_list == [mocker.call(4242, 0), mocker.call(4242, 0)]


@pytest.mark.parametrize("metadata", [{}, {"instance_id": "../invalid"}])
def test_locked_service_requires_valid_instance_id(mocker, metadata):
    path = paths.runtime_state_file()
    state = {"pid": 4242, "host": "localhost", "port": 8048, **metadata}
    mocker.patch.object(processes, "_native", posix)
    kill = mocker.patch("os.kill")

    with exclusive_file_lock(path.with_suffix(".lock")):
        path.write_text(json.dumps(state), encoding="utf-8")
        assert runtime_state.read_live() is None
        assert not runtime_state.request_shutdown()

    kill.assert_not_called()


def test_shutdown_marker_is_removed_on_service_exit(mocker):
    mocker.patch.object(processes, "_native", posix)
    mocker.patch("os.kill")
    runtime_state.write("localhost", 8048)
    assert runtime_state.request_shutdown()

    runtime_state.clear()

    assert not runtime_state.shutdown_requested()
    assert not list(paths.runtime_state_file().parent.glob("stop-*"))


def test_request_shutdown_without_a_live_server_is_false(mocker) -> None:
    mocker.patch.object(runtime_state, "read_live", return_value=None)
    kill = mocker.patch.object(runtime_state.os, "kill")

    assert runtime_state.request_shutdown() is False
    kill.assert_not_called()


@pytest.mark.parametrize("state", [None, [], [1], "server", 42, True])
def test_regression_runtime_state_non_object_is_ignored(state, mocker) -> None:
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")
    kill = mocker.patch.object(runtime_state.os, "kill")

    live = runtime_state.read_live()
    runtime_state.clear()

    assert live is None
    assert path.exists()
    kill.assert_not_called()


@pytest.mark.parametrize("pid", [0, -1, -4242, True, False, 2**32, 2**100])
def test_regression_shutdown_rejects_non_process_pids(pid, mocker) -> None:
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pid": pid, "host": "localhost", "port": 8048}), encoding="utf-8"
    )
    kill = mocker.patch.object(runtime_state.os, "kill")

    sent = runtime_state.request_shutdown()

    assert sent is False
    kill.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("host", None),
        ("host", []),
        ("host", ""),
        ("port", None),
        ("port", "8048"),
        ("port", True),
        ("port", 0),
        ("port", 65536),
    ],
)
def test_read_live_rejects_malformed_server_address(field, value, mocker) -> None:
    state = {"pid": os.getpid(), "host": "localhost", "port": 8048, field: value}
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")
    kill = mocker.patch.object(runtime_state.os, "kill")

    live = runtime_state.read_live()

    assert live is None
    kill.assert_not_called()


def test_read_live_treats_os_pid_overflow_as_invalid(mocker) -> None:
    runtime_state.write("localhost", 8048)
    mocker.patch.object(processes, "_native", posix)
    mocker.patch.object(runtime_state.os, "kill", side_effect=OverflowError)

    live = runtime_state.read_live()

    assert live is None


def test_clear_tolerates_unlink_permission_failure(mocker) -> None:
    runtime_state.write("localhost", 8048)
    mocker.patch.object(Path, "unlink", side_effect=PermissionError)

    runtime_state.clear()

    assert paths.runtime_state_file().exists()


@pytest.mark.parametrize("payload", [b"\xff", b'{"pid":'])
def test_read_live_ignores_damaged_state_bytes(payload, mocker) -> None:
    path = paths.runtime_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    kill = mocker.patch.object(runtime_state.os, "kill")

    live = runtime_state.read_live()

    assert live is None
    kill.assert_not_called()


def test_request_shutdown_failed_write_returns_false(mocker) -> None:
    runtime_state.write("localhost", 8048)
    mocker.patch.object(processes, "_native", posix)
    mocker.patch.object(runtime_state.os, "kill")
    mocker.patch.object(Path, "touch", side_effect=PermissionError)

    sent = runtime_state.request_shutdown()

    assert sent is False


@pytest.mark.parametrize("wait_status,expected", [(0x102, True), (0, False)])
def test_read_live_windows_queries_process_without_signaling(
    mocker, wait_status, expected
) -> None:
    import ctypes

    runtime_state.write("localhost", 8048)
    mocker.patch.object(processes, "_native", windows)
    kernel = mocker.Mock()
    kernel.OpenProcess.return_value = 1234
    kernel.WaitForSingleObject.return_value = wait_status
    mocker.patch.object(ctypes, "WinDLL", return_value=kernel, create=True)
    kill = mocker.patch.object(runtime_state.os, "kill")

    live = runtime_state.read_live()

    assert (live is not None) is expected
    if live is not None:
        assert live["pid"] == os.getpid()
    kernel.OpenProcess.assert_called_once_with(0x100000, False, os.getpid())
    kernel.WaitForSingleObject.assert_called_once_with(1234, 0)
    kernel.CloseHandle.assert_called_once_with(1234)
    kill.assert_not_called()


@pytest.mark.parametrize("error,expected", [(5, True), (87, False)])
def test_read_live_windows_distinguishes_access_denied_from_missing(
    error, expected, mocker
) -> None:
    import ctypes

    runtime_state.write("localhost", 8048)
    mocker.patch.object(processes, "_native", windows)
    kernel = mocker.Mock()
    kernel.OpenProcess.return_value = 0
    mocker.patch.object(ctypes, "WinDLL", return_value=kernel, create=True)
    mocker.patch.object(ctypes, "get_last_error", return_value=error, create=True)
    kill = mocker.patch.object(runtime_state.os, "kill")

    live = runtime_state.read_live()

    assert (live is not None) is expected
    kernel.CloseHandle.assert_not_called()
    kill.assert_not_called()


def test_request_shutdown_windows_does_not_terminate_process(mocker) -> None:
    import ctypes

    runtime_state.write("localhost", 8048)
    mocker.patch.object(processes, "_native", windows)
    kernel = mocker.Mock()
    kernel.OpenProcess.return_value = 1234
    kernel.WaitForSingleObject.return_value = 0x102
    mocker.patch.object(ctypes, "WinDLL", return_value=kernel, create=True)
    kill = mocker.patch.object(runtime_state.os, "kill")

    sent = runtime_state.request_shutdown()

    assert sent is False
    kill.assert_not_called()


def test_write_external_mode_survives_live_state_read(mocker):
    mocker.patch("os.kill")

    runtime_state.write("127.0.0.1", 8048, no_runtime=True)
    state = runtime_state.read_live()

    assert state["no_runtime"] is True
    assert state["model_ref"] is None


def test_write_startup_model_error_survives_live_state_read(mocker):
    mocker.patch("os.kill")
    failure = "unknown provider 'unsupported' (from PHYSICLAW_MODEL env)"

    runtime_state.write("127.0.0.1", 8048, model_error=failure)
    state = runtime_state.read_live()

    assert state["model_error"] == failure
    assert state["model_ref"] is None
