"""Text and image records exchanged by MCP clients, macros and replay tools."""

from collections.abc import Mapping
from typing import Literal, NotRequired, TypedDict


class McpText(TypedDict):
    type: Literal["text"]
    text: str
    _meta: NotRequired[dict[str, object]]


class McpImage(TypedDict):
    type: Literal["image"]
    data: str
    mime_type: str
    _meta: NotRequired[dict[str, object]]


type McpBlock = McpText | McpImage


def block_text(block: Mapping[str, object]) -> str:
    """Return the text, or an empty string if the block omits it."""
    text = block.get("text") or ""
    if not isinstance(text, str):
        raise TypeError("MCP text must be a string")
    return text
