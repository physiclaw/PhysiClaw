"""Build the MCP server and translate tool results and errors into MCP responses."""

import functools
from collections.abc import Awaitable, Callable

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent

from physiclaw import __version__
from physiclaw.common import dumps
from physiclaw.common.doctrine import CONTEXT_DIR, read_instructions
from physiclaw.common.logger import logged
from physiclaw.contract.observation import OBSERVATION_META, view_metadata
from physiclaw.core.orchestration import GestureResult, ObservationMode, ViewResult

_INSTRUCTIONS = read_instructions(CONTEXT_DIR / "PHYSICLAW.md")


def build_mcp() -> MCPServer:
    """Create a server with instructions loaded and no tools or routes registered."""
    return MCPServer("physiclaw", instructions=_INSTRUCTIONS, version=__version__)


mcp = build_mcp()


def tool_boundary[**P, R](fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """Log the call and expose expected rig errors to the MCP client as ToolError.

    Unexpected exceptions propagate to the SDK's error handler.
    """
    logged_fn = logged(fn)

    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await logged_fn(*args, **kwargs)
        except (RuntimeError, ValueError, OSError) as e:
            raise ToolError(str(e)) from e

    return wrapper


GestureReply = list[str | ImageContent] | str

# Gesture hints refer to the attached peek view.
GESTURE_HINTS = {
    "tap": "— read the attached view: did the value/state you targeted change?",
    "double_tap": "— read the attached view: did the zoom / selection land?",
    "long_press": "— locate the menu item in the attached view before tapping it",
    "swipe": "— the attached view shows the page after the swipe",
    "home_screen": (
        "— read the attached view. Home screen visible: the gesture is complete; "
        "no recovery action is needed. Only if App Switcher is visible, dismiss "
        "it by tapping a visible empty area; do not repeat `home_screen`"
    ),
    "go_back": "— if the page stayed open, look for a Back, Close, or Done control",
    "force_quit": (
        "— check the attached view: home screen means done, reopen the app "
        "fresh; anything else means the gesture missed — recover from there"
    ),
    "unlock_phone": "— check the attached view: home screen means unlocked",
    "sequence": "— the attached view follows the last attempted step",
}

CLIPBOARD_HINT = (
    "— if you know the Paste box for this field, use `sequence` to "
    "long-press the field and tap Paste. Otherwise, use `long_press` "
    "and locate Paste in the new view"
)
NO_VIEW_FALLBACK = "(auto-view unavailable — retry `peek` for a fresh image)"


def jpeg_content(data: bytes) -> ImageContent:
    if not data:
        raise ToolError("Camera returned an incomplete screen view")
    return Image(data=data, format="jpeg").to_image_content()


def _view_blocks(
    name: str, view: ViewResult | GestureResult
) -> list[str | ImageContent]:
    """Pair the image with its element listing and observation metadata."""
    if view.jpeg is None or view.listing is None:
        raise ToolError(f"{name} returned an incomplete screen view")
    image = jpeg_content(view.jpeg)
    dumps.save_tool_call(name, view.listing, view.jpeg)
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
        # The client still gets the image and listing if metadata validation fails.
        pass
    return [image, view.listing]


def view_reply(name: str, view: ViewResult) -> list[str | ImageContent]:
    """Keep the quality warning separate from the machine-readable listing."""
    blocks = _view_blocks(name, view)
    if view.warning is not None:
        blocks.append(view.warning)
    return blocks


def gesture_reply(
    name: str, result: GestureResult, observe: ObservationMode
) -> GestureReply:
    """Return the action result even if the requested view is unavailable."""
    if observe == "none":
        return result.text
    if observe == "frame":
        if not result.jpeg:
            return f"{result.text} (frame unavailable — call `frame` for a fresh image)"
        return [result.text, jpeg_content(result.jpeg)]
    if not result.jpeg or result.listing is None:
        return f"{result.text} {NO_VIEW_FALLBACK}"
    separator = "\n" if name == "sequence" else " "
    return [result.text + separator + GESTURE_HINTS[name], *_view_blocks(name, result)]


def clipboard_reply(result: str) -> str:
    return f"{result} {CLIPBOARD_HINT}"
