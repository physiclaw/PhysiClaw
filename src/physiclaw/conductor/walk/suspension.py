"""Save, claim, and validate the checkpoint for a suspended playbook.

Claiming renames the checkpoint before reading it. This prevents cleanup for an
earlier wake from deleting a newer save.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict, TypeGuard
from uuid import uuid4

from physiclaw.common import paths
from physiclaw.common.logger import write_json_atomic
from physiclaw.common.text import read_text
from physiclaw.conductor.spec.model import PlaybookError
from physiclaw.contract.dto import Thinking

SUSPENDED_FILENAME = "suspended.json"
SUSPENDED_SCHEMA = 2


class GateState(TypedDict):
    ask_text: str
    baseline: list[str]
    quoted: float | None
    consented: float | None
    currency: str | None
    total_label: list[str]
    awaiting: bool
    yes: list[str]
    no: list[str]
    replies: list[str]
    revisions_by_run: dict[str, int]


class LedgerState(TypedDict):
    outputs: dict[str, str]
    previous: dict[str, str]
    rounds: dict[str, dict[str, str]]
    said: list[str]
    answers: dict[str, str]
    refused: dict[str, int]
    paid_by_currency: dict[str, float]
    events: list[str]


class ThreadState(TypedDict):
    think: Thinking | None


class RoundCursor(TypedDict):
    key: str
    at: int


class Checkpoint(GateState, LedgerState, ThreadState):
    schema: int
    app: str
    playbook: str
    idx: int
    round: RoundCursor | None
    label: str
    values: dict[str, str]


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


def read_checkpoint(path: Path) -> dict[str, object] | None:
    """Read metadata for ownership checks, including files that cannot resume."""
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def checkpoint_owner(state: Mapping[str, object] | None) -> tuple[str, str] | None:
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


def read_position(path: Path) -> dict[str, object] | None:
    """Check the schema and playbook owner. Restoration validates the remaining fields."""
    data = read_checkpoint(path)
    if (
        data
        and type(data.get("schema")) is int
        and data["schema"] == SUSPENDED_SCHEMA
        and checkpoint_owner(data) is not None
    ):
        return data
    return None


def is_string_map(value: object) -> TypeGuard[dict[str, str]]:
    return isinstance(value, dict) and all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    )


def saved_mapping(value: object) -> dict[object, object]:
    """Accept both mappings and key-value pairs in saved records."""
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError("Invalid saved mapping")
    result: dict[object, object] = {}
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Invalid saved key-value pair")
        key, item = pair
        if not isinstance(key, str) or key in result:
            raise ValueError("Invalid or duplicate saved key")
        result[key] = item
    return result


def saved_record(value: object) -> dict[str, str]:
    record = saved_mapping(value)
    if not is_string_map(record):
        raise ValueError("invalid saved playbook record")
    return record


def saved_strings(value: object) -> list[str]:
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("Invalid saved list of strings")
    return list(value)


def position_index(data: Mapping[str, object], size: int) -> int:
    """Accept an exact node index or the end of the route."""
    idx = data.get("idx")
    if type(idx) is not int or not 0 <= idx <= size:
        raise PlaybookError(f"Invalid saved playbook index {idx!r}")
    return idx


def suspended_ref() -> tuple[str, str] | None:
    """Return the active checkpoint's playbook without loading the pack."""
    data = read_position(suspended_path())
    return checkpoint_owner(data)


def write_suspended(state: Checkpoint) -> None:
    """The one write of the suspension file — the walk's projection."""
    write_json_atomic(suspended_path(), state)


def read_suspended(path: Path | None = None) -> dict[str, object]:
    """The suspension file, schema-checked — raises when it is missing,
    unreadable, or of a schema this build does not know."""
    data = read_position(path or suspended_path())
    if data is None:
        raise ValueError("no suspension this build can read")
    return data
