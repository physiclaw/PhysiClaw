"""Read saved hardware build events, rejecting malformed log records."""

import json
from pathlib import Path

from tests.support.assertions import present


def read_events(path: Path | None) -> list[dict[str, object]]:
    events = []
    with present(path).open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            assert isinstance(event, dict)
            events.append(event)
    return events
