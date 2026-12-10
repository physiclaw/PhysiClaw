"""Read the scripted conversation shared by the debugger and the runtime wake hook."""

import json
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from physiclaw.common.text import read_text

THREAD_SCHEMA = 1
USER = "user"
AGENT = "agent"


ScriptBubble = TypedDict("ScriptBubble", {"from": str, "text": str})


class DebugScript(TypedDict):
    schema: int
    task_id: NotRequired[str | None]
    bubbles: NotRequired[list[ScriptBubble]]
    staged: NotRequired[list[str]]


def read_script(path: Path) -> DebugScript:
    """Return a readable script or raise. Older scripts can omit the task ID."""
    data = json.loads(read_text(path))
    if (
        not isinstance(data, dict)
        or type(data.get("schema")) is not int
        or data["schema"] != THREAD_SCHEMA
    ):
        raise ValueError("unknown debug script schema")
    task_id = data.get("task_id")
    if task_id is not None and (not isinstance(task_id, str) or not task_id):
        raise ValueError("invalid debug task ID")
    bubbles = data.get("bubbles", [])
    if not isinstance(bubbles, list) or any(
        not isinstance(b, dict)
        or b.get("from") not in (USER, AGENT)
        or not isinstance(b.get("text"), str)
        for b in bubbles
    ):
        raise ValueError("invalid debug conversation")
    staged = data.get("staged", [])
    if not isinstance(staged, list) or not all(isinstance(s, str) for s in staged):
        raise ValueError("invalid staged replies")
    return cast(DebugScript, data)
