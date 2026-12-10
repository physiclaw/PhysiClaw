"""Render scripted conversation bubbles as phone screen listings and tool results.

Bubble positions use normalized screen coordinates. The selected messaging
channel supplies the incoming side and the anchors used to identify its thread.
"""

import logging
from itertools import islice

from physiclaw.common import paths
from physiclaw.common.bbox import Bbox
from physiclaw.common.debug_script import USER
from physiclaw.common.listing import Element, format_elements
from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.conductor.spec.conventions import CHANNEL_APP, THREAD_PAGE
from physiclaw.conductor.spec.pages import PagePrint
from physiclaw.conductor.spec.reply import INCOMING_LEFT, incoming_box
from physiclaw.debug.thread import Bubble

log = logging.getLogger(__name__)

# Bubble positions and widths are fractions of the screen dimensions.
_BUBBLE_EDGE = 0.18  # a bubble's near edge, in from the screen's (the avatar)
_BUBBLE_MAX_W = 0.64  # the widest a bubble's line runs
_CHAR_W = 0.04  # one character's width
_BUBBLE_TOP = 0.20  # first bubble's center y, below the anchor chrome
_BUBBLE_STEP = 0.06
# Wrapped rows must stay close enough for the production reply reader to
# recognize one message. Separate bubbles retain the larger gap above.
_LINE_STEP = 0.03
_BUBBLE_BOTTOM = 0.95

# Anchor extents are cosmetic (the matcher verifies centers, not
# widths), so one fixed half-width serves every label.
_ANCHOR_HALF_W = 0.06

# Peek results require a decodable image even when only the listing is used.
TINY_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
    "Hh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAAB"
    "AAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q=="
)


def channel_view() -> tuple[PagePrint | None, Bbox]:
    """Return the thread fingerprint and incoming bubble region for the selected channel.

    An unreadable pack uses the default left-hand region and no fingerprint.
    """
    from physiclaw.conductor.load.pack import load_pack

    try:
        root = paths.pack_root(CHANNEL_APP)
        pack = load_pack(CHANNEL_APP, root=root)
    except Exception:
        log.warning("channel pack unreadable — rendering an anchorless thread")
        return None, INCOMING_LEFT
    pp = next((p for p in pack.prints if p.decl.name == THREAD_PAGE), None)
    return pp, incoming_box(root.name)


def _element(idx: int, label: str, cx: float, cy: float, half_w: float) -> Element:
    return Element(
        id=idx,
        kind="text",
        label=label,
        bbox=(
            max(cx - half_w, 0.0),
            max(cy - 0.015, 0.0),
            min(cx + half_w, 1.0),
            min(cy + 0.015, 1.0),
        ),
        conf=0.99,
    )


def _anchor_elements(pp: PagePrint | None) -> list[Element]:
    """Place each anchor at its learned center, declared region center, or default position."""
    if pp is None:
        return []
    out: list[Element] = []
    for i, a in enumerate(pp.decl.anchors):
        la = pp.learned.anchors.get(a.text) if pp.learned else None
        if la is not None:
            cx, cy = la.cx, la.cy
        elif a.within is not None:
            band = a.within
            cx, cy = (band[0] + band[2]) / 2, (band[1] + band[3]) / 2
        else:
            cx, cy = 0.5, 0.03 + i * 0.045
        out.append(_element(i, a.text, cx, cy, _ANCHOR_HALF_W))
    return out


def render_listing(bubbles: list[Bubble], pp: PagePrint | None, incoming: Bbox) -> str:
    """Return the channel anchors and newest visible bubble lines in reading order."""
    elements = _anchor_elements(pp)
    fit = int((_BUBBLE_BOTTOM - _BUBBLE_TOP) / _BUBBLE_STEP)
    # Read from the newest bubble so a peek only visits the visible tail.
    newest = (
        (bubble_id, bubble.sender, line)
        for bubble_id, bubble in enumerate(reversed(bubbles))
        for raw in reversed(bubble.text.splitlines())
        if (line := raw.strip())
    )
    visible = list(islice(newest, fit))
    y = _BUBBLE_TOP
    user_left = (incoming[0] + incoming[2]) / 2 < 0.5  # the user's side
    previous_bubble = None
    for bubble_id, sender, line in reversed(visible):
        if previous_bubble is not None:
            y += _LINE_STEP if bubble_id == previous_bubble else _BUBBLE_STEP
        cx, half_w = _line_geometry(line, from_left=(sender == USER) == user_left)
        elements.append(_element(len(elements), line, cx, y, half_w))
        previous_bubble = bubble_id
    return format_elements(elements)


def _line_geometry(line: str, *, from_left: bool) -> tuple[float, float]:
    """Return a line's normalized horizontal center and half-width on its sender's side."""
    half_w = min(_BUBBLE_MAX_W, len(line) * _CHAR_W) / 2
    cx = _BUBBLE_EDGE + half_w if from_left else 1.0 - _BUBBLE_EDGE - half_w
    return cx, half_w


def view_blocks(listing: str) -> list[McpBlock]:
    """Build a peek result with an image first so the listing is read as screen text."""
    return [
        {"type": "image", "data": TINY_JPEG_B64, "mime_type": "image/jpeg"},
        {"type": "text", "text": listing},
    ]


def gesture_blocks(action_text: str, listing: str) -> list[McpBlock]:
    """Build a gesture result with the supplied action text followed by the screen view."""
    return [{"type": "text", "text": action_text}, *view_blocks(listing)]
