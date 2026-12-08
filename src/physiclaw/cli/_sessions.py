"""Resolve recorded session references for CLI commands."""

from pathlib import Path

from physiclaw.cli._format import exit_error


def resolve_session_dir(ref: str) -> Path:
    """Return the directory matching a full session ID or a unique suffix.

    Exit with the trace store's diagnostic if the reference is missing or ambiguous.
    """
    from physiclaw.agent.trace.store import resolve_session
    from physiclaw.common import paths

    try:
        return resolve_session(paths.sessions_dir(), ref)
    except LookupError as e:
        exit_error(str(e))
