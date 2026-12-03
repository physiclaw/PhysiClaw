"""The suspension file — the one thing a walk leaves behind.

``playbooks/suspended.json`` holds a walk that asked the user something
and stepped out of the way rather than burning a session waiting: an
ask ran out of patience polling for a reply. It carries the walk's
whole position — cursor, agent outputs, the gate's consent numbers —
so the next wake picks up mid-purchase instead of starting over.

A successful resume consumes the file once. An unreadable or incompatible
checkpoint is set aside for inspection.

This is the ONLY cross-wake state the conductor writes: a playbook on
disk is the grant, so nothing else needs pre-declaring.
"""

import json
from pathlib import Path
from uuid import uuid4

from physiclaw.common import paths
from physiclaw.common.logger import write_json_atomic
from physiclaw.common.text import read_text
from physiclaw.conductor.spec.model import PlaybookError

SUSPENDED_FILENAME = "suspended.json"
SUSPENDED_SCHEMA = 2


def suspended_path() -> Path:
    return paths.playbooks_dir() / SUSPENDED_FILENAME


def clear_suspended() -> bool:
    p = suspended_path()
    if not p.exists():
        return False
    p.unlink()
    return True


def claim_suspended() -> Path | None:
    """Rename the checkpoint atomically so cleanup cannot remove a later save."""
    path = suspended_path()
    if not path.is_file():
        return None
    return path.rename(path.with_name(f"suspended-{uuid4().hex}.json"))


def read_checkpoint(path: Path) -> dict | None:
    """Read metadata for ownership checks, including files that cannot resume."""
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def read_position(path: Path) -> dict | None:
    """Only current checkpoints may resume a walk or debugger step."""
    data = read_checkpoint(path)
    if data and type(data.get("schema")) is int and data["schema"] == SUSPENDED_SCHEMA:
        return data
    return None


def position_index(data: dict, size: int) -> int:
    """Accept an exact node index or the end of the route."""
    idx = data.get("idx")
    if type(idx) is not int or not 0 <= idx <= size:
        raise PlaybookError(f"Invalid saved playbook index {idx!r}")
    return idx


def suspended_ref() -> tuple[str, str] | None:
    """Return the active checkpoint's playbook without loading the pack."""
    data = read_position(suspended_path())
    if (
        data
        and isinstance(data.get("app"), str)
        and isinstance(data.get("playbook"), str)
    ):
        return data["app"], data["playbook"]
    return None


def write_suspended(state: dict) -> None:
    """The one write of the suspension file — the walk's projection."""
    write_json_atomic(suspended_path(), state)


def read_suspended(path: Path | None = None) -> dict:
    """The suspension file, schema-checked — raises when it is missing,
    unreadable, or of a schema this build does not know."""
    data = read_position(path or suspended_path())
    if data is None:
        raise ValueError("no suspension this build can read")
    return data
