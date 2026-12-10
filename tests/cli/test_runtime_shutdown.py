"""Real managed parent/child and loopback MCP lifecycle; no hardware/API.

Run: pytest -m integration tests/cli/test_runtime_shutdown.py
"""

import errno
import os
import re
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from physiclaw.port import processes as process_port
from tests.cli import runtime_shutdown_app as fixture_app
from tests.cli.runtime_shutdown_app import STARTUP_TIMEOUT
from tests.support.assertions import present
from tests.support.windows import WindowsPermissionError
from tests.timing_helpers import WAIT_TIMEOUT

pytestmark = pytest.mark.integration
POSIX_SIGNAL = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Direct POSIX signal delivery; Ctrl+C runs on every OS",
)
if sys.platform == "win32":
    CREATION_FLAGS = subprocess.CREATE_NEW_PROCESS_GROUP
    TERMINATION_SIGNAL = signal.CTRL_BREAK_EVENT
    CLEANUP_SIGNAL = signal.SIGTERM
else:
    CREATION_FLAGS = 0
    TERMINATION_SIGNAL = signal.SIGTERM
    CLEANUP_SIGNAL = signal.SIGKILL

TARGET_ERRORS = (
    "ASGI callable returned without completing response",
    "Session termination failed",
)


async def test_unconfigured_server_serves_mcp_after_hardware_ready_without_agent(
    tmp_path,
):
    import httpx

    from physiclaw.agent.engine.mcp_tool import McpClient
    from physiclaw.common import runtime_state

    with running(tmp_path, "unconfigured") as (parent, path, port):
        output = wait_for(parent, path, "SERVICES_STARTED")
        assert "No provider API key configured" in output
        assert "Starting MCP-only" in output
        assert present(runtime_state.read_live())["no_runtime"] is True
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as http:
            status = await http.get("/api/status")
            assert status.json()["ready"] is False
            assert "MCP tools live" not in path.read_text(encoding="utf-8")
            response = await http.post("/api/ready")
            response.raise_for_status()
        wait_for(parent, path, "MCP tools live")
        async with McpClient(f"http://127.0.0.1:{port}") as client:
            tools = await client.list_tools()
            assert any(tool["name"] == "finish" for tool in tools)
        interrupt(parent)
        parent.wait(timeout=WAIT_TIMEOUT)

    output = path.read_text(encoding="utf-8")
    assert parent.returncode == 0, output
    assert "CHILD_PID=" not in output
    assert "REACT_STARTED" not in output
    assert runtime_state.read_live() is None


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EADDRINUSE, "unavailable port"),
        WindowsPermissionError("unavailable port", 10013),
    ],
)
def test_regression_adjacent_port_selection_retries_unavailable_windows_ports(
    mocker, error: OSError
):
    first_control = mocker.MagicMock()
    first_bridge = mocker.MagicMock()
    control = mocker.MagicMock()
    bridge = mocker.MagicMock()
    first_control.__enter__.return_value = first_control
    first_bridge.__enter__.return_value = first_bridge
    control.__enter__.return_value = control
    bridge.__enter__.return_value = bridge
    first_control.getsockname.return_value = ("127.0.0.1", 50000)
    control.getsockname.return_value = ("127.0.0.1", 50002)
    first_bridge.bind.side_effect = error
    mocker.patch.object(fixture_app, "sys", SimpleNamespace(platform="win32"))
    mocker.patch.object(
        fixture_app,
        "socket",
        SimpleNamespace(
            socket=mocker.Mock(
                side_effect=[first_control, first_bridge, control, bridge]
            )
        ),
    )

    with fixture_app.reserved_ports() as (port, listeners):
        assert port == 50002
        assert listeners == (control, bridge)

    first_bridge.__exit__.assert_called_once()
    bridge.bind.assert_called_once_with(("0.0.0.0", 50003))


def test_regression_adjacent_port_selection_does_not_hide_unexpected_errors(mocker):
    control, bridge = mocker.MagicMock(), mocker.MagicMock()
    control.__enter__.return_value = control
    bridge.__enter__.return_value = bridge
    control.getsockname.return_value = ("127.0.0.1", 50000)
    bridge.bind.side_effect = OSError(errno.EIO, "unexpected bind failure")
    mocker.patch.object(
        fixture_app,
        "socket",
        SimpleNamespace(socket=mocker.Mock(side_effect=[control, bridge])),
    )

    with pytest.raises(OSError, match="unexpected bind failure"):
        with fixture_app.reserved_ports():
            pytest.fail("unexpected bind error was swallowed")


@contextmanager
def reserved_parent(tmp_path, mode):
    path = tmp_path / "process.log"
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "no_proxy": "127.0.0.1,localhost,::1",
    }
    with path.open("a", encoding="utf-8") as output:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("runtime_shutdown_app.py")),
                "parent",
                mode,
            ],
            creationflags=CREATION_FLAGS,
            stdin=subprocess.PIPE,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            output_text = wait_for(proc, path, "LISTENERS_RESERVED=")
            port = int(present(re.search(r"LISTENERS_RESERVED=(\d+)", output_text))[1])
            yield proc, path, port
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=WAIT_TIMEOUT)
            assert proc.stdin is not None
            proc.stdin.close()
            # Do not leave a child behind even when a regression fails a test.
            match = re.search(r"CHILD_PID=(\d+)", path.read_text(encoding="utf-8"))
            if match:
                pid = int(match[1])
                try:
                    if process_port.pid_alive(pid):
                        os.kill(pid, CLEANUP_SIGNAL)
                except OSError:
                    if process_port.pid_alive(pid):
                        raise


def start_parent(proc):
    proc.stdin.write(b"s")
    proc.stdin.flush()


@contextmanager
def running(tmp_path, mode):
    with reserved_parent(tmp_path, mode) as result:
        start_parent(result[0])
        yield result


def interrupt(proc, sig=None):
    if sig is not None:
        proc.send_signal(sig)
        return
    # The fixture injects Python's Ctrl+C on its own main thread. This needs
    # no shared desktop console and leaves the real server/EOF shutdown intact.
    proc.stdin.write(b"\n")
    proc.stdin.flush()


def release_hardware(proc):
    proc.stdin.write(b"r")
    proc.stdin.flush()


def wait_for(proc, path, text, *, timeout=STARTUP_TIMEOUT):
    deadline = time.monotonic() + timeout
    while True:
        # Poll before reading so an exited process's final output is included.
        code = proc.poll()
        output = path.read_text(encoding="utf-8")
        if text in output:
            return output
        if code is not None or time.monotonic() >= deadline:
            pytest.fail(
                f"Waiting for {text!r} failed (timeout={timeout}s, "
                f"returncode={code}):\n{output}"
            )
        time.sleep(0.02)


def finished(proc, path, port):
    proc.wait(timeout=WAIT_TIMEOUT)
    output = path.read_text(encoding="utf-8")
    assert "Runtime child reaped" in output, output
    child = int(present(re.search(r"CHILD_PID=(\d+)", output))[1])
    # os.kill(pid, 0) terminates a process on Windows instead of probing it.
    assert not process_port.pid_alive(child), output
    for number in (port, port + 1):
        with socket.socket() as sock:
            sock.settimeout(0.2)
            assert sock.connect_ex(("127.0.0.1", number)) != 0
    return output


@pytest.mark.parametrize(
    "mode, marker",
    [
        ("cooldown", "REACT_DONE"),
        ("tool", "TOOL_STARTED"),
        ("model", "MCP_READY"),
        ("not-ready", "ready=False"),
    ],
)
@pytest.mark.parametrize(
    "sig",
    [
        pytest.param(None, id="ctrl-c"),
        pytest.param(signal.SIGINT, id="sigint", marks=POSIX_SIGNAL),
        pytest.param(
            TERMINATION_SIGNAL,
            id="ctrl-break" if sys.platform == "win32" else "sigterm",
        ),
    ],
)
def test_managed_exit_keeps_services_alive_for_cleanup(tmp_path, mode, marker, sig):
    with running(tmp_path, mode) as (proc, path, port):
        wait_for(proc, path, marker)
        interrupt(proc, sig)
        if mode == "tool":
            wait_for(proc, path, "Runtime stop requested")
            release_hardware(proc)
        output = finished(proc, path, port)
    assert proc.returncode == 0, output
    assert not any(error in output for error in (*TARGET_ERRORS, "cancel scope")), (
        output
    )
    ordered = [
        "CLOSE_MCP_DONE",
        "CHILD_EXIT",
        "Runtime child reaped",
        "Control service stopping",
        "Phone bridge stopping",
        "HARDWARE_SHUTDOWN",
    ]
    positions = [output.index(item) for item in ordered]
    assert positions == sorted(positions)
    assert output.count("REACT_STARTED") <= 1
    if mode == "tool":
        assert output.index("HARDWARE_DONE") < output.index("CLOSE_MCP_DONE")
    if mode == "model":
        assert "TOOL_STARTED" not in output
    if mode == "not-ready":
        assert "MCP client connected" not in output


@pytest.mark.parametrize(
    "mode, marker",
    [
        ("unresponsive", "CHILD_UNRESPONSIVE"),
        ("early-exit", "SERVICES_STARTED"),
        ("startup-failure", "deliberate startup-failure"),
        ("bridge-failure", "deliberate bridge-failure"),
    ],
)
def test_abnormal_exit_is_bounded_and_reaps_child(tmp_path, mode, marker):
    with running(tmp_path, mode) as (proc, path, port):
        # Imports and startup must not consume the shutdown deadline.
        wait_for(proc, path, marker)
        if mode not in {"startup-failure", "bridge-failure"}:
            interrupt(proc)
        output = finished(proc, path, port)
    if mode == "unresponsive":
        assert "Runtime exit forced (timeout)" in output
    if mode == "startup-failure":
        assert "deliberate startup-failure" in output
    if mode == "bridge-failure":
        assert "phone bridge failed" in output
    if mode == "early-exit":
        assert "code=0" in output
        assert "Fatal Python error" not in output


@pytest.mark.parametrize("wait_for_kill", [False, True], ids=["finishes", "killed"])
def test_repeated_interrupt_forces_exit_without_repeating_cleanup(
    tmp_path, wait_for_kill
):
    with running(tmp_path, "tool") as (proc, path, port):
        wait_for(proc, path, "TOOL_STARTED")
        interrupt(proc)
        wait_for(proc, path, "Requesting runtime exit", timeout=WAIT_TIMEOUT)
        interrupt(proc)
        wait_for(proc, path, "Runtime exit forced (interrupt)", timeout=WAIT_TIMEOUT)
        if wait_for_kill:
            # Keep the tool blocked until its client is gone, as on a hard exit.
            wait_for(proc, path, "Runtime child reaped", timeout=WAIT_TIMEOUT)
        release_hardware(proc)
        output = finished(proc, path, port)
    assert "Runtime exit forced (interrupt)" in output
    assert proc.returncode == 0, output
    assert "asyncio.exceptions.CancelledError" not in output, output
    if wait_for_kill:
        assert "CHILD_EXIT" not in output, output
        assert "Control service cleanup timed out" not in output, output
    assert output.count("Runtime child reaped") == 1
    assert output.index("HARDWARE_DONE") < output.index("Phone bridge stopping")


def test_server_first_negative_control_detects_wrong_order(tmp_path):
    with running(tmp_path, "server-first") as (proc, path, port):
        wait_for(proc, path, "REACT_DONE")
        interrupt(proc)
        output = finished(proc, path, port)
    assert output.index("Control service stopping") < output.index(
        "Requesting runtime exit"
    ), output
    # Forced termination on Windows can prevent the child from logging its
    # session error. Require failure evidence without depending on that race.
    assert any(error in output for error in (*TARGET_ERRORS, "Runtime exit forced")), (
        output
    )


def test_no_runtime_server_and_standalone_runtime_keep_real_mcp_lifecycle(tmp_path):
    with running(tmp_path, "external") as (parent, path, port):
        wait_for(parent, path, "MCP tools live")
        with path.open("a", encoding="utf-8") as output:
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("runtime_shutdown_app.py")),
                    "child",
                    f"http://127.0.0.1:{port}",
                    "standalone",
                ],
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "PYTHONIOENCODING": "utf-8",
                    "NO_PROXY": "*",
                    "no_proxy": "*",
                },
            )
            try:
                wait_for(child, path, "REACT_DONE")
                interrupt(child)
                child.wait(timeout=WAIT_TIMEOUT)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=WAIT_TIMEOUT)
                assert child.stdin is not None
                child.stdin.close()
        interrupt(parent)
        parent.wait(timeout=WAIT_TIMEOUT)
    output = path.read_text(encoding="utf-8")
    assert child.returncode == 0, output
    assert "CLOSE_MCP_DONE" in output
    assert parent.returncode == 0, output
    assert not any(error in output for error in (*TARGET_ERRORS, "cancel scope"))


def test_regression_listeners_remain_reserved_until_services_start(tmp_path):
    with reserved_parent(tmp_path, "external") as (parent, path, port):
        # The subprocess is blocked on its start command: neither service has
        # listened yet, and both addresses must already belong to that process.
        for host, offset in (("127.0.0.1", 0), ("0.0.0.0", 1)):
            with socket.socket() as competitor:
                with pytest.raises(OSError) as caught:  # noqa: PT011 -- errno is asserted below.
                    competitor.bind((host, port + offset))
            assert caught.value.errno == errno.EADDRINUSE
        start_parent(parent)
        wait_for(parent, path, "MCP tools live")
        interrupt(parent)
        parent.wait(timeout=WAIT_TIMEOUT)

    assert parent.returncode == 0, path.read_text(encoding="utf-8")
