"""Request shutdown of the runtime subprocess and wait for it to exit.

The normal stop path closes the child's stdin while the HTTP server remains
available for cleanup. The shutdown deadline or a force request can trigger
termination.
"""

import asyncio
import logging
import subprocess
import time
from collections.abc import Callable
from typing import Protocol

log = logging.getLogger(__name__)
GRACE_SECONDS = 30.0
FORCE_SECONDS = 5.0


class ControlPipe(Protocol):
    def close(self) -> None: ...


class RuntimeProcess(Protocol):
    @property
    def stdin(self) -> ControlPipe | None: ...
    @property
    def pid(self) -> int: ...
    @property
    def returncode(self) -> int | None: ...
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, *, timeout: float) -> int: ...


class ManagedRuntime:
    def __init__(self, proc: RuntimeProcess, *, timeout: float = GRACE_SECONDS) -> None:
        self.proc = proc
        self.timeout = timeout
        self._requested = False
        self._reaped = False

    def request_stop(self) -> None:
        """Close the runtime's control pipe once to request a graceful exit. This does
        not wait for the process.
        """
        if self._requested:
            return
        self._requested = True
        log.info("Requesting runtime exit (stdin EOF)")
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                log.warning("Runtime control pipe close failed", exc_info=True)

    async def stop(self, force: Callable[[], bool] = lambda: False) -> None:
        """Request a graceful exit and wait without blocking the event loop.

        If the deadline expires or force returns true, terminate and wait for the
        child in a worker thread.
        """
        if self._reaped:
            return
        self.request_stop()
        deadline = time.monotonic() + self.timeout
        while self.proc.poll() is None:
            forced = force()
            if forced or time.monotonic() >= deadline:
                log.warning(
                    "Runtime exit forced (%s)", "interrupt" if forced else "timeout"
                )
                # wait/terminate must not block MCP DELETEs or bridge requests.
                await asyncio.to_thread(terminate_child, self.proc)
                break
            await asyncio.sleep(0.05)
        self._record_exit()

    def close(self) -> None:
        """Abnormal/startup fallback when the serving loop is unavailable."""
        if self._reaped:
            return
        self.request_stop()
        if self.proc.poll() is None:
            log.warning("Runtime exit forced (control server unavailable)")
            terminate_child(self.proc)
        self._record_exit()

    def _record_exit(self) -> None:
        self._reaped = True
        log.info(
            "Runtime child reaped (pid=%s, code=%s)",
            self.proc.pid,
            self.proc.returncode,
            extra={"event": "runtime.reaped"},
        )


def terminate_child(proc: RuntimeProcess, timeout: float = FORCE_SECONDS) -> None:
    """Terminate the child and wait up to timeout seconds. If it still runs, kill it
    and wait once more with the same timeout.
    """
    if proc.poll() is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.warning("Runtime did not terminate; killing pid=%s", proc.pid)
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            proc.wait(timeout=timeout)
