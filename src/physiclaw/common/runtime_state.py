"""Publish the running service's address and identity and route shutdown requests to
that launch.

The process ID can be reused after a crash. Readers also check the service lock,
and shutdown markers are specific to the launch.
"""

import json
import logging
import os
import re
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from physiclaw.common import paths
from physiclaw.common.text import read_text, write_text_atomic
from physiclaw.port import processes
from physiclaw.port.locks import FileLockBusy, exclusive_file_lock

log = logging.getLogger(__name__)
_instance_id: str | None = None


class LiveState(TypedDict):
    """Server identity and address validated by read_live."""

    pid: int
    instance_id: str
    host: str
    port: int
    # Optional metadata comes from disk and is not part of the identity check.
    service: NotRequired[object]
    no_runtime: NotRequired[object]
    model_ref: NotRequired[object]
    model_source: NotRequired[object]
    model_error: NotRequired[object]
    started_at: NotRequired[object]


def _stop_path(instance_id: str) -> Path:
    return paths.runtime_state_file().with_name(f"stop-{instance_id}")


def shutdown_requested() -> bool:
    """Return whether a stop marker exists for the launch published by this process."""
    return _instance_id is not None and _stop_path(_instance_id).exists()


def write(
    host: str,
    port: int,
    *,
    model_ref: str | None = None,
    model_source: str | None = None,
    model_error: str | None = None,
    no_runtime: bool = False,
    service: str | None = None,
) -> None:
    """Record this process as the running server. Overwrites any prior file.

    ``model_ref`` / ``model_source`` capture the `provider/model` ref the
    server resolved at startup so ``physiclaw doctor`` in a different
    shell can report the live choice instead of re-running ``resolve()``
    against a shell that doesn't have the env var set. ``model_error``
    preserves a failed startup selection for the same reason. ``no_runtime``
    identifies an external MCP session, which needs no provider credentials.
    ``service`` identifies a standalone CLI listener for graceful handoff.
    """
    global _instance_id
    instance_id = uuid.uuid4().hex
    p = paths.runtime_state_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        p,
        json.dumps(
            {
                "pid": os.getpid(),
                "instance_id": instance_id,
                "host": host,
                "port": port,
                "model_ref": model_ref,
                "model_source": model_source,
                "model_error": model_error,
                "no_runtime": no_runtime,
                "started_at": time.time(),
                **({"service": service} if service else {}),
            }
        ),
    )
    _instance_id = instance_id


def _read_state(path: Path) -> dict[str, object] | None:
    try:
        state = json.loads(read_text(path))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def clear() -> None:
    """Remove only the state and stop request belonging to this launch."""
    global _instance_id
    instance_id, _instance_id = _instance_id, None
    if instance_id is None:
        return
    p = paths.runtime_state_file()
    try:
        _stop_path(instance_id).unlink(missing_ok=True)
        state = _read_state(p)
        if (
            state
            and state.get("pid") == os.getpid()
            and state.get("instance_id") == instance_id
        ):
            p.unlink()
    except OSError:
        pass


def read_live() -> LiveState | None:
    """Return the recorded server state if its process is still alive.

    Returns ``None`` for missing/malformed state or a stale pid.
    Doesn't delete stale files — the next ``server`` start overwrites them.
    """
    state = _read_state(paths.runtime_state_file())
    if state is None:
        return None
    pid, host, port = state.get("pid"), state.get("host"), state.get("port")
    # Zero/negative pids signal process groups on POSIX. Windows accepts
    # a DWORD, so larger integers could wrap to an unrelated process.
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        return None
    if not isinstance(host, str) or not host or type(port) is not int:
        return None
    instance_id = state.get("instance_id")
    if not isinstance(instance_id, str) or not re.fullmatch(
        "[0-9a-f]{32}", instance_id
    ):
        return None
    if not 1 <= port <= 65535 or not _pid_alive(pid):
        return None
    live = cast(LiveState, state)
    if pid == os.getpid() and instance_id == _instance_id:
        return live
    # The service holds this lock for its entire lifetime.
    try:
        with exclusive_file_lock(paths.runtime_lock_file()):
            return None
    except FileLockBusy:
        return live
    except OSError:
        log.warning("Cannot verify the running service lock", exc_info=True)
        return None


def request_shutdown(expected: Mapping[str, object] | None = None) -> bool:
    """Return whether a shutdown marker was written for the current service launch.

    If expected is supplied, the live record must still match it. A successful
    write does not confirm that the service has stopped.
    """
    state = read_live()
    if state is None or (expected is not None and state != expected):
        log.warning("The recorded service changed or stopped")
        return False
    if not processes.remote_shutdown_supported():
        log.warning(
            "graceful remote shutdown unsupported on this platform — stop it yourself"
        )
        return False
    instance_id = state["instance_id"]
    try:
        _stop_path(instance_id).touch()
        return True
    except OSError:
        log.warning("Could not request service shutdown", exc_info=True)
        return False


def _pid_alive(pid: int) -> bool:
    """True if a process with this pid currently exists."""
    return processes.pid_alive(pid)
