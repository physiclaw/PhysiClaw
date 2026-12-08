"""Save, claim, and validate the checkpoint for a suspended playbook.

Claiming renames the checkpoint before reading it. This prevents cleanup for an
earlier wake from deleting a newer save.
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


def checkpoint_owner(state: dict | None) -> tuple[str, str] | None:
    """Return the app and playbook named by a checkpoint, regardless of its schema."""
    if state is None:
        return None
    app, name = state.get("app"), state.get("playbook")
    if (
        isinstance(app, str)
        and app.strip()
        and isinstance(name, str)
        and name.strip()
        and "/" not in app
        and "/" not in name
    ):
        return app, name
    return None


def read_position(path: Path) -> dict | None:
    """Return a current-schema checkpoint with an identifiable playbook, or None."""
    data = read_checkpoint(path)
    if (
        data
        and type(data.get("schema")) is int
        and data["schema"] == SUSPENDED_SCHEMA
        and checkpoint_owner(data) is not None
    ):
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
    return (data["app"], data["playbook"]) if data is not None else None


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
