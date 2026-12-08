"""Persist the scripted debugger conversation and its pending wake.

Writers lock the entire read, update, and publication. A replacement script gets
a new task ID so the runtime can discard a wake intended for its predecessor.
"""

import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from physiclaw.common import paths
from physiclaw.common.debug_script import AGENT, THREAD_SCHEMA, USER, read_script
from physiclaw.common.logger import write_json_atomic
from physiclaw.port.locks import exclusive_file_lock

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Bubble:
    sender: str  # USER | AGENT
    text: str


@dataclass
class Thread:
    """The conversation so far and the user replies awaiting release."""

    bubbles: list[Bubble] = field(default_factory=list)
    staged: list[str] = field(default_factory=list)
    # Identifies this task even when a replacement has identical conversation text.
    task_id: str | None = field(default=None, compare=False, kw_only=True)


def thread_path() -> Path:
    return paths.debug_thread_file()


def load(*, strict: bool = False) -> Thread:
    """Return the conversation, or an empty thread when no script exists.

    A damaged script appears empty in status displays. Updates and simulated
    observations use strict mode to avoid replacing it or inventing a conversation.
    """
    p = thread_path()
    try:
        data = read_script(p)
        return Thread(
            bubbles=[Bubble(b["from"], b["text"]) for b in data.get("bubbles", [])],
            staged=data.get("staged", []),
            task_id=data.get("task_id"),
        )
    except FileNotFoundError:
        return Thread()
    except (OSError, ValueError, RecursionError) as exc:
        if strict:
            raise OSError(f"cannot read debug script {p}: {exc}") from exc
        log.warning("debug thread %s unreadable — ignoring", p, exc_info=True)
        return Thread()


def save(thread: Thread, *, wake_description: str | None = None) -> None:
    """Replace the script and its pending wake under the writer lock."""
    with _thread_lock():
        thread = replace(thread, task_id=uuid4().hex)
        _write(thread)
        if wake_description is None:
            paths.debug_wake_file().unlink(missing_ok=True)
        else:
            _write_wake(thread, wake_description)


def clear(*, missing_ok: bool = False) -> list[str]:
    """Remove the script and pending wake together and return the filenames removed."""
    with _thread_lock():
        removed = []
        script = thread_path()
        for path in (script, paths.debug_wake_file()):
            try:
                path.unlink()
            except FileNotFoundError:
                if path == script and not missing_ok:
                    raise
            else:
                removed.append(path.name)
        return removed


def _thread_lock() -> AbstractContextManager[None]:
    # Stable inode, shared by CLI and runtime processes. No phone or model work
    # runs under this lock; five seconds bounds a stalled filesystem update.
    return exclusive_file_lock(thread_path().with_suffix(".lock"), timeout=5)


def _write(thread: Thread) -> None:
    """Publish while the caller holds the lock across the entire update."""
    write_json_atomic(
        thread_path(),
        {
            "schema": THREAD_SCHEMA,
            "task_id": thread.task_id,
            "bubbles": [{"from": b.sender, "text": b.text} for b in thread.bubbles],
            "staged": list(thread.staged),
        },
    )


def _write_wake(thread: Thread, description: str) -> None:
    write_json_atomic(
        paths.debug_wake_file(), {"task_id": thread.task_id, "description": description}
    )


def seed(task: str, replies: list[str], *, wake: bool = False) -> None:
    """Start a fresh task, discarding the previous wake even if none is requested."""
    save(
        Thread(bubbles=[Bubble(sender=USER, text=task)], staged=list(replies)),
        wake_description=f"debug: user sent a message: {task!r}" if wake else None,
    )


def stage(replies: list[str], *, wake_if_suspended: bool = False) -> bool:
    """Append replies and return whether a wake was armed for a suspended walk."""
    from physiclaw.conductor.walk.suspension import suspended_ref

    with _thread_lock():
        thread = load(strict=True)
        thread.staged.extend(replies)
        _write(thread)
        # Check after publication so a walk that is still polling can see the reply.
        if not wake_if_suspended or suspended_ref() is None:
            return False
        if not thread.task_id:
            # Bind a legacy script only when replacing its pending wake.
            thread.task_id = uuid4().hex
            _write(thread)
        _write_wake(thread, "debug: user replied")
        return True


def record_send(message: str) -> list[Bubble]:
    """Append the agent's message and return the visible bubbles.

    Keep staged replies pending so the send result can serve as the baseline
    for detecting a new reply.
    """
    with _thread_lock():
        thread = load(strict=True)
        thread.bubbles.append(Bubble(sender=AGENT, text=message))
        _write(thread)
        return thread.bubbles


def peek_bubbles() -> list[Bubble]:
    """Return the visible bubbles, releasing one staged reply if the agent spoke last."""
    with _thread_lock():
        thread = load(strict=True)
        if thread.staged and thread.bubbles and thread.bubbles[-1].sender == AGENT:
            released = thread.staged.pop(0)
            thread.bubbles.append(Bubble(sender=USER, text=released))
            _write(thread)
            log.info("debug thread: released staged reply %r", released)
        return thread.bubbles
