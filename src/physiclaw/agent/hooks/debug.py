"""Claim one scripted wake for a runtime running in debug mode.

A pending wake file cannot wake a production runtime. Claiming it before reading
prevents the same trigger from being replayed and leaves a newly arriving wake
pending. A task-specific wake is discarded if its task can no longer be verified.
"""

import logging
import os
from pathlib import Path
from uuid import uuid4

from physiclaw.agent.runtime.hook import Trigger, register
from physiclaw.common import paths
from physiclaw.common.config import DEBUG_ENV_VAR
from physiclaw.common.debug_script import read_script
from physiclaw.common.text import load_json, read_text
from physiclaw.port.locks import FileLockBusy, exclusive_file_lock

log = logging.getLogger(__name__)


def wake_path() -> Path:
    return paths.debug_wake_file()


def _current_task(task_id: object) -> bool:
    """Match a wake to its script. A legacy wake also works when no script exists."""
    if task_id is not None and (not isinstance(task_id, str) or not task_id):
        return False
    try:
        script = read_script(paths.debug_thread_file())
    except FileNotFoundError:
        return task_id is None
    except (OSError, ValueError, RecursionError):
        return False
    return script.get("task_id") == task_id


@register
def debug_wake() -> Trigger | None:
    if not os.environ.get(DEBUG_ENV_VAR):
        return None
    p = wake_path()
    if not p.exists():
        return None
    claimed = p.with_name(f".{p.name}.{uuid4().hex}.claimed")
    try:
        # Concurrent MoveFileEx calls on Windows can open the same source
        # before either rename finishes. Serialize claims so exactly one
        # consumer owns the file; release before reading to admit new wakes.
        with exclusive_file_lock(p.with_suffix(".claim.lock")):
            p.replace(claimed)
    except (FileNotFoundError, FileLockBusy):
        return None  # another consumer or CLI clear already took this wake
    description = "debug wake"
    task_id = None
    try:
        payload = load_json(read_text(claimed))
        if not isinstance(payload, dict):
            raise ValueError("expected a debug wake object")
        task_id = payload.get("task_id")
        value = payload.get("description")
        if isinstance(value, str) and value.strip():
            description = value
    except (OSError, ValueError):
        log.warning("debug wake file unreadable")
    finally:
        try:
            claimed.unlink(missing_ok=True)
        except OSError as exc:
            # The claim is no longer a wake; cleanup failure must not lose
            # the trigger or touch a new wake published at the original path.
            log.warning("could not remove consumed debug wake: %s", exc)
    if not _current_task(task_id):
        return None
    log.info("debug wake fired: %s", description)
    return Trigger(description=description, source="debug")
