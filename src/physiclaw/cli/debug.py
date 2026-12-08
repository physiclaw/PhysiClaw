"""Manage scripted conversations and wakes for debug sessions."""

import os
from typing import Annotated

import typer

from physiclaw.cli._format import exit_error
from physiclaw.common import paths
from physiclaw.common.config import DEBUG_ENV_VAR, MACRO_FAILURE_ENV_VAR
from physiclaw.port.locks import FileLockBusy


def debug(
    task: Annotated[
        str | None,
        typer.Option(
            "--task",
            help="Start a run with this message from the user.",
        ),
    ] = None,
    reply: Annotated[
        list[str] | None,
        typer.Option(
            "--reply",
            help="Stage a reply for the next scripted peek after an agent send. "
            "Repeat to queue more replies.",
        ),
    ] = None,
    wake: Annotated[
        bool,
        typer.Option(
            "--wake/--no-wake",
            help="Arm a wake for a runtime in debug mode. With --reply alone, "
            "arm it only when a playbook is suspended.",
        ),
    ] = True,
    macro_failure: Annotated[
        bool,
        typer.Option(
            "--macro-failure/--no-macro-failure",
            help="Request server shutdown for inspection if a macro aborts during replay. "
            "Enabled by default when this command starts the server. "
            "An already running server keeps its setting.",
        ),
    ] = True,
    status: Annotated[
        bool, typer.Option("--status", help="Show the harness state.")
    ] = False,
    clear: Annotated[
        bool, typer.Option("--clear", help="Reset thread and wake.")
    ] = False,
) -> None:
    """Stage a task and scripted replies for the debug runtime.

    With --task, start a debug server if none is running. Channel actions still
    run on the phone. Use a test chat and start outside the messaging app.
    """
    from physiclaw.debug import thread as vthread

    if clear:
        _clear()
        return
    if status:
        _status()
        return
    if task is None and not reply:
        exit_error("nothing to do — pass --task (and --reply), or --status/--clear")
    replies = reply or []
    count = f"{len(replies)} {'reply' if len(replies) == 1 else 'replies'}"
    try:
        if task is not None:
            vthread.seed(task, replies, wake=wake)
            wake_armed = wake
            message = f"Started a scripted thread with {task!r} and {count} staged."
        else:
            wake_armed = vthread.stage(replies, wake_if_suspended=wake)
            message = f"Added {count} to the scripted thread."
    except (OSError, FileLockBusy) as e:
        exit_error(f"could not update debug thread: {e}")
    typer.echo(message)
    if wake_armed:
        typer.echo("Wake armed for a runtime in debug mode.")
    if task is not None:
        _run_server_if_none(macro_failure)


def _run_server_if_none(macro_failure: bool) -> None:
    """Start a foreground debug server if none is running.

    Its runtime subprocess inherits the debug settings. An existing server
    keeps the settings it started with.
    """
    from physiclaw.common import runtime_state

    if runtime_state.read_live() is not None:
        typer.echo(
            "A server is already running. It uses the scripted conversation "
            "only in debug mode and keeps its current settings."
        )
        return
    os.environ[DEBUG_ENV_VAR] = "1"
    if macro_failure:
        os.environ[MACRO_FAILURE_ENV_VAR] = "1"
    else:
        os.environ.pop(MACRO_FAILURE_ENV_VAR, None)
    typer.echo(
        "no live server — starting one in debug mode (hot start"
        + (", macro aborts request server shutdown" if macro_failure else "")
        + ")…"
    )
    from physiclaw.cli.server import server

    server(hot_start=True)


def _status() -> None:
    from physiclaw.conductor.walk.suspension import suspended_ref
    from physiclaw.debug import thread as vthread

    thread = vthread.load()
    for b in thread.bubbles:
        typer.echo(f"  {b.sender:>5}: {b.text}")
    typer.echo(f"staged: {thread.staged}")
    typer.echo(f"wake armed: {paths.debug_wake_file().exists()}")
    ref = suspended_ref()
    typer.echo(f"suspended walk: {f'{ref[0]}/{ref[1]}' if ref else False}")


def _clear() -> None:
    from physiclaw.debug import thread as vthread

    try:
        removed = vthread.clear(missing_ok=True)
    except (OSError, FileLockBusy) as e:
        exit_error(f"could not clear the debug script: {e}")
    typer.echo(f"cleared: {', '.join(removed) or '(nothing to clear)'}")
