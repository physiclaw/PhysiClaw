"""Argument types, constraints and descriptions published in MCP tool schemas."""

from typing import Annotated

from pydantic import Field

from physiclaw.common.gesture_vocab import CLIPBOARD_MAX_CHARS
from physiclaw.core.orchestration import ObservationMode

Observe = Annotated[
    ObservationMode,
    Field(
        description=(
            "View after the action or sequence, when available. "
            "`peek` waits for the screen to settle and adds an image and element listing. "
            "`frame` adds a plain JPEG after the stylus parks. "
            "`none` returns only the action result."
        )
    ),
]

# Accept JSON numbers, including integer endpoints, without coercing strings or booleans.
_BboxCoord = Annotated[float, Field(strict=True, ge=0.0, le=1.0)]

Bbox = Annotated[
    list[_BboxCoord],
    Field(
        description=(
            "Screen bbox [left, top, right, bottom] as 0-1 decimals, "
            "with left < right and top < bottom."
        ),
        min_length=4,
        max_length=4,
    ),
]


ClipboardText = Annotated[
    str,
    Field(
        description="Plain text to copy to the phone's clipboard. Pass the string directly.",
        min_length=1,
        max_length=CLIPBOARD_MAX_CHARS,
    ),
]


# The orchestrator validates each step as it runs so it can report partial results.
SequenceActions = Annotated[
    list[dict[str, object]],
    Field(
        description="Run 2–5 steps in order. Each step has a `tool_name` and an `arg`.",
        min_length=2,
        max_length=5,
    ),
]
