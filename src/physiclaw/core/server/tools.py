"""Declare MCP tools in catalog order. The SDK publishes their signatures and docstrings."""

import asyncio

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent

from physiclaw.core import PhysiClaw
from physiclaw.core.orchestration import ViewResult
from physiclaw.core.orchestration.gestures import Direction, Size, Speed
from physiclaw.core.server.mcp import (
    GestureReply,
    clipboard_reply,
    gesture_reply,
    jpeg_content,
    tool_boundary,
    view_reply,
)
from physiclaw.core.server.types import Bbox, ClipboardText, Observe, SequenceActions
from physiclaw.core.server.video import STREAM, StreamInfo


def register(mcp: MCPServer, physiclaw: PhysiClaw) -> None:
    """Register every MCP tool on the given MCPServer instance."""

    # ─── See ─────────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def peek() -> list[str | ImageContent]:
        """Read the phone screen with the overhead camera when you need a fresh view.

        Leaves the phone UI untouched. Use after waiting, after a screenshot,
        or when a gesture's attached view is missing or still loading.

        Returns an upright JPEG followed by an element listing. Detected
        icons are numbered on the image. For a listed target, copy its
        four normalized screen coordinates from the row.

            id [kind] "label" [left,top,right,bottom] conf

        If the listing contains only its header, measure the visible target's
        normalized box from the JPEG. By default, gestures return their
        action result followed by this camera view when available.
        """
        view = await asyncio.to_thread(physiclaw.peek)
        return view_reply("peek", view)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def screenshot() -> list[str | ImageContent]:
        """Capture an iOS screenshot for fine detail or targets the camera misses.

        Returns a JPEG and element listing in the same format as `peek`.
        Detection uses the native resolution. Normalized boxes also apply
        to the returned JPEG if it was resized.

        Taking a screenshot can open an overlay. Call `peek` before tapping
        a captured box to confirm the target is still in the same place.
        """
        jpeg, listing = await asyncio.to_thread(physiclaw.screenshot)
        view = ViewResult(jpeg, listing, detect=physiclaw.enabled_detectors)
        return view_reply("screenshot", view)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def frame() -> ImageContent:
        """Get a single unannotated camera image of the phone screen.

        Returns an upright, perspective-corrected JPEG without moving the
        stylus. The stylus may be visible. Use `peek` for an element listing.
        """
        jpeg = await asyncio.to_thread(physiclaw.frame)
        return jpeg_content(jpeg)

    @mcp.tool(structured_output=True)
    @tool_boundary
    async def stream() -> StreamInfo:
        """Get the URL for a live view of the phone screen.

        Returns a relative URL, media type and maximum frame rate. Open the
        URL on the MCP host and port to receive unannotated camera images
        over MJPEG. Close the HTTP connection to stop viewing.
        """
        return STREAM

    # ─── Act ─────────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def tap(bbox: Bbox, observe: Observe = "peek") -> GestureReply:
        """Tap the center of a target box to activate a control or select an item.

        Check the target after tapping. The camera can report
        `screen: no visible change` even when a value or toggle has changed.
        If the value is unreadable, inspect it before acting. If you confirm
        it stayed the same, retry at most once.
        """
        result = await asyncio.to_thread(physiclaw.tap, bbox, observe=observe)
        return gesture_reply("tap", result, observe)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def double_tap(bbox: Bbox, observe: Observe = "peek") -> GestureReply:
        """Tap the center of a box twice to zoom or select a word."""
        result = await asyncio.to_thread(physiclaw.double_tap, bbox, observe=observe)
        return gesture_reply("double_tap", result, observe)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def long_press(bbox: Bbox, observe: Observe = "peek") -> GestureReply:
        """Hold the center of a box to open a context menu or enter edit mode.

        To paste clipboard text, long-press the destination field. If Paste
        appears, use its box from the new view.
        """
        result = await asyncio.to_thread(physiclaw.long_press, bbox, observe=observe)
        return gesture_reply("long_press", result, observe)

    # ─── Swipe ───────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def swipe(
        bbox: Bbox,
        direction: Direction,
        size: Size = "m",
        speed: Speed = "medium",
        observe: Observe = "peek",
    ) -> GestureReply:
        """Swipe from the center of a box to scroll, change pages, or dismiss a card.

        Direction follows the stylus on the phone screen. Swipe up to reveal
        items farther down a list. Size sets the fraction of screen width
        for horizontal strokes or height for vertical strokes. The sizes
        `s`, `m`, `l`, `xl`, and `xxl` correspond to 10%, 30%, 50%, 75%,
        and 90%. The stroke stops at the screen edge if it reaches it sooner.
        """
        result = await asyncio.to_thread(
            physiclaw.swipe, bbox, direction, size, speed, observe=observe
        )
        return gesture_reply("swipe", result, observe)

    # ─── Navigate ────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def home_screen(observe: Observe = "peek") -> GestureReply:
        """Swipe up from the bottom edge to leave an app for the Home Screen.

        Stop when the Home Screen is visible. If the gesture opens the App
        Switcher, tap an empty area outside the cards to dismiss it.
        """
        result = await asyncio.to_thread(physiclaw.home_screen, observe=observe)
        return gesture_reply("home_screen", result, observe)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def go_back(observe: Observe = "peek") -> GestureReply:
        """Try to go back one screen by swiping right from the left edge.

        If the page stays open, look for a Back control. In a full-screen
        photo viewer, a sideways swipe may change photos. Use the viewer's
        Close or Done control to leave it.
        """
        result = await asyncio.to_thread(physiclaw.go_back, observe=observe)
        return gesture_reply("go_back", result, observe)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def force_quit(observe: Observe = "peek") -> GestureReply:
        """Close the current app from the App Switcher when normal navigation is stuck.

        Swipes away the current app's card and dismisses the switcher.
        Confirm the Home Screen is visible before reopening the app.
        """
        result = await asyncio.to_thread(physiclaw.force_quit, observe=observe)
        return gesture_reply("force_quit", result, observe)

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def unlock_phone(observe: Observe = "peek") -> GestureReply:
        """Unlock the test phone when it is locked and uses the passcode `111111`.

        Wakes the phone and enters the code. Locating the keypad always
        requires OCR. Check that the phone unlocked.
        If the keypad was missed and the phone is still locked, retry once.
        If it remains locked, stop and report the failure.
        """
        result = await asyncio.to_thread(physiclaw.unlock_phone, observe=observe)
        return gesture_reply("unlock_phone", result, observe)

    # ─── Text ────────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def send_to_clipboard(text: ClipboardText) -> str:
        """Copy text to the phone's clipboard for pasting into a field.

        Returns a text confirmation. Long-press the destination field and tap
        Paste (粘贴). If the field rejects paste, use the keyboard.
        """
        result = await asyncio.to_thread(physiclaw.send_to_clipboard, text)
        return clipboard_reply(result)

    # ─── Sequence ────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @tool_boundary
    async def sequence(
        actions: SequenceActions, observe: Observe = "peek"
    ) -> GestureReply:
        """Run 2–5 actions together when all targets are known and no step needs a fresh view.

        Ground each target in the current view or use a still-valid saved
        box or learned screen layout.
        For example, bundle a long press and a Paste tap if the field's Paste
        box is already known. Make payment and order-confirmation taps
        individually from a fresh view.

        Each action has `tool_name` and `arg`. For `tap`, `double_tap`, and
        `long_press`, pass the box itself as `arg`. For `swipe`, pass an
        object with `bbox`, `direction`, and optional `size` and `speed`.
        For `send_to_clipboard`, pass the text string.

        The result lists each attempted step. Execution stops at the first
        reported failure and earlier actions stay in effect. By default,
        one camera view follows the last attempted step.
        """
        result = await asyncio.to_thread(physiclaw.sequence, actions, observe=observe)
        return gesture_reply("sequence", result, observe)
