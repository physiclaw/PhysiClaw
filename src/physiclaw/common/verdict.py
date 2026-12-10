"""Separate tool-generated action reports from screen listings and interpret
screen-change markers.

A camera comparison reports visible change. Macro completion is recorded separately
because even an aborted macro may have changed the screen.
"""

import re
from collections.abc import Iterable, Mapping, Sequence

from physiclaw.common.mcp_blocks import block_text

# Appended to gesture results as ` | <marker>`. The agent's doctrine
# (PHYSICLAW § Unchanged screen) explains how to read them, and tests on
# both sides pin the exact bytes — reword only with a coordinated change.
SCREEN_CHANGED = "screen: changed"
SCREEN_UNCHANGED = "screen: no visible change"

# The first text block carries this structural outcome in MCP `_meta`.
# An aborted macro may change the screen; visible change is not macro success.
MACRO_OK_META = "physiclaw/macro_ok"
# A successful replay may cover only the caller's selected range of steps.
MACRO_COMPLETE_META = "physiclaw/macro_complete"

_SEPARATOR = " | "


def attach(result: str, changed: bool | None) -> str:
    """Return the action text with its screen-change verdict when one is available.

    Neutralize any marker already in the text, including when the comparison
    produced no verdict.
    """
    result = defang(result)
    if changed is None:
        return result
    return f"{result}{_SEPARATOR}{SCREEN_CHANGED if changed else SCREEN_UNCHANGED}"


def defang(text: str) -> str:
    """Neutralize verdict-marker bytes already inside `text` (`:` → ` -`).

    The forgery defense, named on its own: composed action text normally
    can't contain a marker, but echoed content can — an error message
    repr-ing an agent argument is enough — and a pre-existing marker would
    forge the verdict the engine parses. `attach` defangs before writing
    its own marker. Read a composed result's verdict through `action_text`
    so quoted screen text stays outside verdict parsing.
    """
    for marker in (SCREEN_UNCHANGED, SCREEN_CHANGED):
        if marker in text:
            text = text.replace(marker, marker.replace(":", " -"))
    return text


def action_text(blocks: Sequence[Mapping[str, object]]) -> str:
    """Return the leading action text block, or an empty string when the reply starts
    with a view. Use this text to parse a gesture verdict.
    """
    if not blocks or blocks[0].get("type") != "text":
        return ""  # a view reply composes no action text
    return block_text(blocks[0])


def all_text(blocks: Iterable[Mapping[str, object]]) -> str:
    """Join all text blocks from the tool result in their original order."""
    return "\n".join(block_text(b) for b in blocks if b.get("type") == "text")


def screen_text(blocks: Sequence[Mapping[str, object]]) -> str:
    """Return listing text from the block immediately following the image, or an empty
    string if that block has no text.

    For legacy replies without an image, join text after the leading action block.
    Screen guards use this portion so they cannot match arguments echoed by an
    action.
    """
    for i, block in enumerate(blocks):
        if block.get("type") == "image":
            return all_text(blocks[i + 1 : i + 2])
    # Older text-only replies can still carry screen text after the action.
    return all_text(blocks[1:])


def has_image(blocks: Iterable[Mapping[str, object]]) -> bool:
    """Return whether the reply contains an image block."""
    return any(b.get("type") == "image" for b in blocks)


def parse(result_text: str) -> bool | None:
    """Return True for visible change, False for no visible change, or None for no
    marker.

    Pass only server-generated action text. OCR can contain marker-like text from
    the phone. If both markers occur, the unchanged verdict takes precedence.
    """
    if SCREEN_UNCHANGED in result_text:
        return False
    if SCREEN_CHANGED in result_text:
        return True
    return None


def failure_line(tool: str, action: str) -> str | None:
    """Read a partial failure from core-composed action text, never OCR.

    A sequence or macro can return normally after some actions succeeded.
    This identifies that outcome without changing the tool-result error flag.
    """
    lines = action.splitlines()
    if (
        tool == "run_macro"
        and lines
        and lines[0].startswith("macro ")
        and ": ABORTED at step " in lines[0]
    ):
        return lines[0]
    if tool == "sequence":
        return next(
            (line for line in lines if re.match(r"^\d+ \S+ FAIL \(", line)), None
        )
    return None
