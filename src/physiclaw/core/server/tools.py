"""All MCP tools — the agent's surface for controlling the phone.

Mental model: **See → Act**. Take a photo, pick a bbox, do something there.

Each docstring is consumed twice: the first sentence becomes the inline
`## Tooling` card bullet from the session action catalog,
and the full docstring becomes the JSONSchema action `description`
inside the TurnOutput envelope. So the first sentence must carry "what + when" on
its own; param semantics and return shape go in the body below.

All tools are async — blocking hardware I/O runs in a thread pool via
asyncio.to_thread() so the event loop stays free for HTTP routes.

Source order here is wire order. MCPServer registers tools in decorator-
call order (module top-to-bottom), and the MCP `list_tools()` RPC
replays them in that order. The engine combines MCP tools with eligible
local handlers, so this source order determines the action order in the
TurnOutput schema and Tooling index. LLMs show mild
position bias, so keep the most-reached-for tools (`peek`, `tap`) near
the top and don't shuffle without reason.

Layering: each tool body is ONE core call + ONE reply step (a
`_*_reply` adapter, or a trailing hint on text-only tools) — no other
logic. The core stays transport-agnostic (it returns
bytes/str/GestureResult, never MCP types); this module is the MCP
boundary, so wire shapes, the `Image` type, the hint text they carry,
and the `ToolError` translation (`_boundary`) live here and nowhere
deeper.
"""

import asyncio
import functools
from typing import Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from physiclaw.common.dumps import save_tool_call
from physiclaw.common.logger import logged
from physiclaw.contract.observation import OBSERVATION_META, view_metadata
from physiclaw.core import PhysiClaw
from physiclaw.core.orchestration import GestureResult, ViewResult
from physiclaw.core.server.types import Bbox, ClipboardText, SequenceActions

# ─── Trailing hints ───────────────────────────────────────────
#
# Each tool ends with a short hint that nudges the agent toward the
# correct next step. These are part of the prompt contract — silent
# edits change agent behavior with no signal. Tests pin every hint by
# constant, so any rewording surfaces as a failed test.
#
# Gesture tools carry their own fused post-gesture view, so their hints
# say "read the attached view" — a hint that said "`peek` to verify"
# would cause the exact wasted turn the fused view removes.
#
HINT_VIEW_AFTER_TAP = (
    "— read the attached view: did the value/state you targeted change?"
)
HINT_VIEW_AFTER_DOUBLE_TAP = "— read the attached view: did the zoom / selection land?"
HINT_VIEW_AFTER_LONG_PRESS = (
    "— the attached view shows the revealed popover / menu; tap your "
    "target from its listing"
)
HINT_VIEW_AFTER_SWIPE = "— the attached view shows the page after the swipe"
HINT_VIEW_AFTER_HOME = (
    "— read the attached view. Home screen visible: the gesture is complete; "
    "no recovery action is needed. Only if App Switcher is visible, dismiss "
    "it by tapping a visible empty area; do not repeat `home_screen`"
)
HINT_VIEW_AFTER_BACK = "— check the attached view: did navigation pop?"
HINT_VIEW_AFTER_FORCE_QUIT = (
    "— check the attached view: home screen means done, reopen the app "
    "fresh; anything else means the gesture missed — recover from there"
)
HINT_VIEW_AFTER_UNLOCK = "— check the attached view: home screen means unlocked"
HINT_AFTER_CLIPBOARD = (
    "— now paste it. Target field's Paste box learned (SYSTEM § Screen "
    "layout) or already grounded? Bundle `long_press` + `tap` Paste (+ the "
    "next grounded taps) in ONE `sequence`. Otherwise: `long_press` the "
    "field, then tap Paste from its attached view"
)
HINT_VIEW_AFTER_SEQUENCE = "— the attached view shows the state after the final step"

# Appended instead of a view when the camera/detector hiccupped.
NO_VIEW_FALLBACK = "(auto-view unavailable — retry `peek` for a fresh image)"


def _view_reply(name: str, view: ViewResult | GestureResult) -> list:
    """Attach view metadata and include the listing when detection ran."""
    if view.jpeg is None:
        return []
    save_tool_call(name, view.listing, view.jpeg)
    image = Image(data=view.jpeg, format="jpeg").to_image_content()
    try:
        image.meta = {
            OBSERVATION_META: view_metadata(
                view.jpeg,
                view.listing,
                detect=view.detect,
                source="screenshot" if name == "screenshot" else "camera",
                observed_after=view.observed_after,
                quality_warning=view.warning,
            )
        }
    except ValueError:
        # A bad view must still reach the LLM; it provides no decision evidence.
        pass
    return [image] if view.listing is None else [image, view.listing]


def _gesture_reply(name: str, res: GestureResult, hint: str) -> str | list:
    """Return the action result and view, or a recovery hint if capture failed."""
    blocks = _view_reply(name, res)
    if not blocks:
        return f"{res.text} {NO_VIEW_FALLBACK}"
    text = res.text if res.listing is None else f"{res.text} {hint}"
    return [text, *blocks]


# The rig's declared failure vocabulary. `HardwareError` and
# `ClipboardSyncError` are RuntimeErrors; `TimeoutError`, `ConnectionError`,
# and pyserial's `SerialException` are OSErrors. Everything else that
# escapes a tool body is a bug, not a failure the model can act on.
_SURFACED = (RuntimeError, ValueError, OSError)


def _boundary(fn):
    """The tool boundary: log the call, then carry a failure's text out.

    The SDK forwards only `ToolError` text; a bare "Error executing tool
    <name>" is all a client sees of anything else. The agent, the
    conductor, and every external client read that text ("Hardware not
    set up", "stylus offline"), so the rig's declared failures re-raise
    verbatim. Anything else is a bug and keeps the SDK's masking: the
    traceback is logged once at ERROR, and the model gets no fragment
    of it to act on."""
    logged_fn = logged(fn)

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await logged_fn(*args, **kwargs)
        except _SURFACED as e:
            raise ToolError(str(e)) from e

    return wrapper


def register(mcp: MCPServer, physiclaw: PhysiClaw) -> None:
    """Register every MCP tool on the given MCPServer instance."""

    # ─── See ─────────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @_boundary
    async def peek() -> list:
        """Read the phone screen with the overhead camera when you need a fresh view.

        Leaves the phone UI untouched. Use after waiting, after a screenshot,
        or when a gesture's attached view is missing or still loading.

        Returns an upright JPEG. By default, icons are numbered on the image
        and a listing gives icon and OCR text boxes in normalized screen
        coordinates. Copy the target's four coordinates from its row.

            id [kind] "label" [left,top,right,bottom] conf

        The listing covers the detectors enabled at startup. With both off,
        the reply contains only the JPEG. Gestures return their action result
        followed by this camera view when available.
        """
        view = await asyncio.to_thread(physiclaw.peek)
        reply = _view_reply("peek", view)
        if view.warning is not None and view.listing is not None:
            reply.append(view.warning)
        return reply

    @mcp.tool(structured_output=False)
    @_boundary
    async def screenshot() -> list:
        """Capture an iOS screenshot for fine detail or targets the camera misses.

        Enabled detectors read the screenshot at native resolution. The
        returned JPEG may be smaller. Use its normalized boxes when recording
        a screen layout.

        Taking a screenshot can open an overlay. Call `peek` before tapping
        a captured box to confirm the target is still in the same place.
        """
        jpeg, listing = await asyncio.to_thread(physiclaw.screenshot)
        return _view_reply(
            "screenshot", ViewResult(jpeg, listing, detect=physiclaw.enabled_detectors)
        )

    # ─── Act ─────────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @_boundary
    async def tap(bbox: Bbox) -> list | str:
        """Tap the center of a target box to activate a control or select an item.

        Check the target in the attached view. The camera can report
        `screen: no visible change` even when a value or toggle has changed.
        If the value is unreadable, inspect it before acting. If you confirm
        it stayed the same, retry at most once.
        """
        res = await asyncio.to_thread(physiclaw.tap, bbox)
        return _gesture_reply("tap", res, HINT_VIEW_AFTER_TAP)

    @mcp.tool(structured_output=False)
    @_boundary
    async def double_tap(bbox: Bbox) -> list | str:
        """Tap the center of a box twice to zoom or select a word."""
        res = await asyncio.to_thread(physiclaw.double_tap, bbox)
        return _gesture_reply("double_tap", res, HINT_VIEW_AFTER_DOUBLE_TAP)

    @mcp.tool(structured_output=False)
    @_boundary
    async def long_press(bbox: Bbox) -> list | str:
        """Hold the center of a box to open a context menu or enter edit mode.

        To paste clipboard text, long-press the destination field. If Paste
        appears, use its box from the attached view.
        """
        res = await asyncio.to_thread(physiclaw.long_press, bbox)
        return _gesture_reply("long_press", res, HINT_VIEW_AFTER_LONG_PRESS)

    # ─── Swipe ───────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @_boundary
    async def swipe(
        bbox: Bbox,
        direction: Literal["up", "down", "left", "right"],
        size: Literal["s", "m", "l", "xl", "xxl"] = "m",
        speed: Literal["slow", "medium", "fast"] = "medium",
    ) -> list | str:
        """Swipe from the center of a box to scroll, change pages, or dismiss a card.

        Direction follows the stylus on the phone screen. Swipe up to reveal
        items farther down a list. Size sets the fraction of screen width
        for horizontal strokes or height for vertical strokes. The sizes
        `s`, `m`, `l`, `xl`, and `xxl` correspond to 10%, 30%, 50%, 75%,
        and 90%. The stroke stops at the screen edge if it reaches it sooner.
        """
        res = await asyncio.to_thread(physiclaw.swipe, bbox, direction, size, speed)
        return _gesture_reply("swipe", res, HINT_VIEW_AFTER_SWIPE)

    # ─── Navigate ────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @_boundary
    async def home_screen() -> list | str:
        """Swipe up from the bottom edge to leave an app for the Home Screen.

        Stop when the Home Screen is visible. If the gesture opens the App
        Switcher, tap an empty area outside the cards to dismiss it.
        """
        res = await asyncio.to_thread(physiclaw.home_screen)
        return _gesture_reply("home_screen", res, HINT_VIEW_AFTER_HOME)

    @mcp.tool(structured_output=False)
    @_boundary
    async def go_back() -> list | str:
        """Swipe right from the left edge to return to the previous screen in an app.

        Check the attached view. If the page stays open, look for a Back
        control. In a full-screen photo viewer, a sideways swipe may change
        photos. Use the viewer's Close or Done control to leave it.
        """
        res = await asyncio.to_thread(physiclaw.go_back)
        return _gesture_reply("go_back", res, HINT_VIEW_AFTER_BACK)

    @mcp.tool(structured_output=False)
    @_boundary
    async def force_quit() -> list | str:
        """Close the current app from the App Switcher when normal navigation is stuck.

        Swipes away the current app's card and dismisses the switcher.
        Confirm the Home Screen is visible before reopening the app.
        """
        res = await asyncio.to_thread(physiclaw.force_quit)
        return _gesture_reply("force_quit", res, HINT_VIEW_AFTER_FORCE_QUIT)

    @mcp.tool(structured_output=False)
    @_boundary
    async def unlock_phone() -> list | str:
        """Unlock the test phone when it is locked and uses the passcode `111111`.

        Requires OCR. Wakes the phone, opens the keypad, and enters the code.
        Check the attached view to confirm it unlocked. If the keypad was
        missed and the phone is still locked, retry once. If it remains
        locked, stop and report the failure.
        """
        res = await asyncio.to_thread(physiclaw.unlock_phone)
        return _gesture_reply("unlock_phone", res, HINT_VIEW_AFTER_UNLOCK)

    # ─── Text ────────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @_boundary
    async def send_to_clipboard(text: ClipboardText) -> str:
        """Copy text to the phone's clipboard for pasting into a field.

        After the copy succeeds, long-press the destination field and tap
        Paste (粘贴). If the field rejects paste, use the keyboard.
        """
        result = await asyncio.to_thread(physiclaw.send_to_clipboard, text)
        return f"{result} {HINT_AFTER_CLIPBOARD}"

    # ─── Sequence ────────────────────────────────────────────

    @mcp.tool(structured_output=False)
    @_boundary
    async def sequence(actions: SequenceActions) -> list | str:
        """Run 2–5 actions together when all targets are known and no step needs a fresh view.

        Take each target box from the current listing, a still-valid saved
        row, or a learned screen layout.
        For example, bundle a long press and a Paste tap if the field's Paste
        box is already known. Make payment and order-confirmation taps
        individually from a fresh view.

        Each action has `tool_name` and `arg`. For `tap`, `double_tap`, and
        `long_press`, pass the box itself as `arg`. For `swipe`, pass an
        object with `bbox`, `direction`, and optional `size` and `speed`.
        For `send_to_clipboard`, pass the text string.

        The result lists each attempted step. Execution stops at the first
        reported failure and earlier actions stay in effect. The attached
        view shows the screen after the last attempted step.
        """
        res = await asyncio.to_thread(physiclaw.sequence, actions)
        return _gesture_reply("sequence", res, f"\n{HINT_VIEW_AFTER_SEQUENCE}")
