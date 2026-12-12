"""Native inheritance windows close even when process setup fails."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from hardware.port import locks
from hardware.port.backends import windows


def test_invalid_inherited_lock_is_ignored(tmp_path, monkeypatch):
    stale = str(1 << 100)
    monkeypatch.setenv("PHYSICLAW_HW_LOCK_FD", stale)
    monkeypatch.setenv("PHYSICLAW_HW_LOCK_HANDLE", stale)
    path = tmp_path / "output.lock"
    with locks.output_lock(path), pytest.raises(BlockingIOError), locks.file_lock(path):
        pytest.fail("a stale lock descriptor bypassed the output lock")


def test_help_does_not_forward_output_lock_and_restores_parent_environment(monkeypatch):
    monkeypatch.setenv("PHYSICLAW_HW_LOCK_FD", "123")
    monkeypatch.setenv("PHYSICLAW_HW_LOCK_HANDLE", "456")

    with locks.without_output_lock_inheritance():
        assert "PHYSICLAW_HW_LOCK_FD" not in os.environ
        assert "PHYSICLAW_HW_LOCK_HANDLE" not in os.environ

    assert os.environ["PHYSICLAW_HW_LOCK_FD"] == "123"
    assert os.environ["PHYSICLAW_HW_LOCK_HANDLE"] == "456"


def test_help_failure_restores_parent_output_lock_environment(monkeypatch):
    monkeypatch.setenv("PHYSICLAW_HW_LOCK_HANDLE", "456")

    with pytest.raises(ValueError, match="invalid help request"):
        with locks.without_output_lock_inheritance():
            raise ValueError("invalid help request")

    assert os.environ["PHYSICLAW_HW_LOCK_HANDLE"] == "456"


@pytest.mark.skipif(os.name != "nt", reason="Native Windows byte-range locks")
@pytest.mark.parametrize("acquire", [locks.file_lock, locks.output_lock])
def test_regression_empty_locked_file_reports_contention(tmp_path, acquire):
    if sys.platform != "win32":
        pytest.skip("Needs Windows handles")
    import msvcrt

    path = tmp_path / "output.lock"
    with path.open("w+b", buffering=0) as holder:
        msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)

        with pytest.raises(BlockingIOError):
            with acquire(path):
                pytest.fail("a second caller acquired the empty-file lock")

    assert path.read_bytes() == b""


@pytest.mark.parametrize(
    ("stale", "error"),
    [("not-a-number", None), ("123", OSError), (str(1 << 100), OverflowError)],
)
def test_windows_child_ignores_stale_lock_handles(stale, error, mocker, monkeypatch):
    native_os = SimpleNamespace(
        environ={"PHYSICLAW_HW_LOCK_HANDLE": stale},
        get_handle_inheritable=mocker.Mock(side_effect=error),
        set_handle_inheritable=mocker.Mock(),
    )
    monkeypatch.setattr(windows, "os", native_os)
    with windows.child_inheritance() as options:
        assert options == {}
    native_os.set_handle_inheritable.assert_not_called()


def test_windows_startup_failure_restores_handle_inheritability(mocker, monkeypatch):
    native_os = SimpleNamespace(
        environ={"PHYSICLAW_HW_LOCK_HANDLE": "123"},
        get_handle_inheritable=mocker.Mock(return_value=False),
        set_handle_inheritable=mocker.Mock(),
    )
    monkeypatch.setattr(windows, "os", native_os)
    monkeypatch.setattr(
        windows,
        "subprocess",
        SimpleNamespace(STARTUPINFO=mocker.Mock(side_effect=OSError("startup setup"))),
    )

    with pytest.raises(OSError, match="startup setup"):
        with windows.child_inheritance():
            pytest.fail("startup failed before a child could be launched")

    assert native_os.set_handle_inheritable.call_args_list == [
        mocker.call(123, True),
        mocker.call(123, False),
    ]


def test_windows_recycled_handle_with_unreadable_metadata(tmp_path, mocker):
    inherited = nullcontext((mocker.Mock(), 123))
    mocker.patch.object(windows, "_inherited_lock", return_value=inherited)
    native_os = mocker.patch.object(windows, "os", wraps=os)
    native_os.fstat.side_effect = PermissionError("Access denied")
    mocker.patch.object(windows, "lock_stream", side_effect=BlockingIOError("busy"))

    with (
        pytest.raises(BlockingIOError, match="busy"),
        windows.output_lock(tmp_path / "output.lock"),
    ):
        pytest.fail("a recycled handle bypassed the output lock")


@pytest.mark.skipif(os.name != "nt", reason="Native Windows handle recycling")
def test_recycled_pipe_handle_is_not_an_inherited_output_lock(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Needs Windows handles")
    import msvcrt

    read_fd, write_fd = os.pipe()
    path = tmp_path / "output.lock"
    with os.fdopen(read_fd, "rb", buffering=0), os.fdopen(write_fd, "wb", buffering=0):
        monkeypatch.setenv(
            "PHYSICLAW_HW_LOCK_HANDLE", str(msvcrt.get_osfhandle(read_fd))
        )

        with locks.output_lock(path):
            acquired = True

    assert acquired and path.is_file()
