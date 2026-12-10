"""Store the session's working notes and attach the current text to outgoing model
requests.
"""

from typing import TYPE_CHECKING

from physiclaw.common.config import CONFIG
from physiclaw.contract.dto import Message, UserMessage

if TYPE_CHECKING:
    from physiclaw.agent.engine.session import Session

# Scratchpad ships in every prompt for the rest of the session, so its size is
# a per-turn token cost — this cap is a working-memory ceiling, not a dumping
# ground (a cart list, target bboxes, a short draft fit; a whole screen dump
# does not). Over it, `write` rejects with "summarize first". Config knob.
MAX_CHARS = CONFIG.engine.scratchpad_max_chars


def write(session: "Session", content: str) -> str:
    """Replace `session.scratchpad`. Returns the model-facing status
    string. Raises `ValueError` on oversize input. Whitespace-only
    content normalizes to empty — the stored value and the reported
    status stay in sync."""
    if len(content) > MAX_CHARS:
        raise ValueError(
            f"{len(content)} chars > {MAX_CHARS} cap. Summarize before writing."
        )
    if not content.strip():
        session.scratchpad = ""
        return "scratchpad cleared"
    session.scratchpad = content
    return f"scratchpad updated ({len(content)} chars)"


def inject_tail(messages: list[Message], content: str) -> list[Message]:
    """Return `messages + [<scratchpad>...</scratchpad>]` when content is
    non-empty; else `messages` unchanged. Original list is not mutated."""
    if not content.strip():
        return messages
    return messages + [UserMessage(content=f"<scratchpad>\n{content}\n</scratchpad>")]
