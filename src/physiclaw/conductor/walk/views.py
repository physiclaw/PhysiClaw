"""Read text, screen listings, and captured frames from the engine's tool results."""

from collections.abc import Reversible

from physiclaw.common.listing import Screen
from physiclaw.contract.dto import ImageBlock, Message, TextBlock, ToolResultMessage


def result_for(history: Reversible[Message], call_id: str) -> ToolResultMessage | None:
    """Return the most recent tool result with the requested call ID, or None."""
    for msg in reversed(history):
        if isinstance(msg, ToolResultMessage) and msg.tool_call_id == call_id:
            return msg
    return None


def screen_of(result: ToolResultMessage) -> Screen:
    """Parse a screen listing from the text in a tool result."""
    return Screen.read(text_of(result))


def text_of(result: ToolResultMessage) -> str:
    """Return the result's text, joining multipart text blocks in order."""
    if isinstance(result.content, str):
        return result.content
    return "\n".join(b.text for b in result.content if isinstance(b, TextBlock))


def frame_of(result: ToolResultMessage) -> ImageBlock | None:
    """Return the last image block from the result, or None if it contains no image."""
    if isinstance(result.content, str):
        return None
    return next(
        (b for b in reversed(result.content) if isinstance(b, ImageBlock)), None
    )
