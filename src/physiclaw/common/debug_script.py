"""Read the scripted conversation shared by the debugger and the runtime wake hook."""

import json
from pathlib import Path

from physiclaw.common.text import read_text

THREAD_SCHEMA = 1
USER = "user"
AGENT = "agent"


def read_script(path: Path) -> dict:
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
    return data
