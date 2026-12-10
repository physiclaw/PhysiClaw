"""Graceful handoff between the main server and the AssistiveTouch test."""

import typer

from physiclaw.cli._format import exit_error, info
from physiclaw.common import paths, runtime_state
from physiclaw.port.locks import FileLockBusy, exclusive_file_lock

ASSISTIVE_TOUCH_SERVICE = "test-assistive-touch"
STOP_TIMEOUT_SECONDS = 30.0


def stop_service(live: runtime_state.LiveState) -> None:
    """Request shutdown and wait for the service lock to become available.

    An already stopped service needs no handoff. If the live service cannot be
    stopped or the lock stays busy past the timeout, exit with an error. The
    command never force-kills the process.
    """
    pid = live["pid"]
    label = (
        "AssistiveTouch test"
        if live.get("service") == ASSISTIVE_TOUCH_SERVICE
        else "PhysiClaw server"
    )
    if not runtime_state.request_shutdown(live):
        if runtime_state.read_live() is None:
            return  # It closed between selection and handoff.
        exit_error(f"Stop the {label} with Ctrl-C in its terminal, then try again.")
    typer.echo(info(f"Stopping {label} (pid {pid})…"))
    try:
        with exclusive_file_lock(
            paths.runtime_lock_file(),
            timeout=STOP_TIMEOUT_SECONDS,
        ):
            return
    except FileLockBusy:
        exit_error(f"The {label} is still shutting down. Wait, then try again.")
    except OSError as exc:
        exit_error(f"Could not stop the {label}: {exc}")
