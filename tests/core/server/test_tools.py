"""Tests for `physiclaw.core.server.tools` — MCP tool registrations.

Each tool is registered via `@mcp.tool()` and delegates to a method on
the PhysiClaw orchestrator via `asyncio.to_thread`. We feed register a
fake mcp that records and exposes each registered tool, then invoke
each one and verify it dispatches with the right args, returns the
right shape, and ends with the right hint constant.

Hint strings are pinned to module-level constants in `tools.py`. Any
silent reword to a hint surfaces here as a failed test — the hints
are part of the prompt contract sent to the agent.
"""

from __future__ import annotations

import base64
from unittest.mock import MagicMock

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import ImageContent, TextContent

from physiclaw.common.gesture_vocab import CAMERA_VIEW_TOOLS
from physiclaw.common.listing import KINDS
from physiclaw.contract.observation import OBSERVATION_META, read_observation
from physiclaw.core.orchestration import GestureResult, ViewResult
from physiclaw.core.server import tools as tools_mod

# ---------- Fake MCP ----------


class FakeMcp:
    """Records every @mcp.tool()'d coroutine in registration order."""

    def __init__(self) -> None:
        self.tools: dict = {}
        self.tool_kwargs: dict = {}

    def tool(self, **kwargs):
        def deco(fn):
            self.tools[fn.__name__] = fn
            self.tool_kwargs[fn.__name__] = kwargs
            return fn

        return deco


# ---------- helpers ----------


@pytest.fixture
def registered(mocker):
    """Build a registered mcp + a bare-mock physiclaw.

    Each test stubs only the orchestrator methods it touches. The
    fixture itself sets nothing — fewer cross-test couplings, easier
    to add new tools."""
    mcp = FakeMcp()
    pl = MagicMock()
    pl.enabled_detectors = KINDS
    mocker.patch.object(tools_mod, "save_tool_call")
    tools_mod.register(mcp, pl)
    return mcp, pl


def _gr(text: str, *, with_view: bool = True):
    """Fake GestureResult for orchestrator mocks."""
    if with_view:
        return GestureResult(text=text, jpeg=b"VIEW", listing="LISTING")
    return GestureResult(text=text)


def _image_block(image: ImageContent) -> dict:
    return {
        "type": "image",
        "data": image.data,
        "mime_type": image.mime_type,
        "_meta": image.meta,
    }


def _assert_view_reply(out, prefix: str, hint: str) -> None:
    """Pin the fused-view reply shape: [text-with-hint, Image, listing]."""
    assert isinstance(out, list) and len(out) == 3
    assert out[0].startswith(prefix)
    assert out[0].endswith(hint)
    assert isinstance(out[1], ImageContent)
    assert base64.b64decode(out[1].data) == b"VIEW"
    assert out[2] == "LISTING"


# ---------- Registration ----------


def test_register_wires_all_expected_tools(registered) -> None:
    """Every documented tool is registered. Set-based — answers
    'is anything missing or extra' independent of order."""
    mcp, _ = registered

    expected = {
        "peek",
        "screenshot",
        "tap",
        "double_tap",
        "long_press",
        "swipe",
        "home_screen",
        "go_back",
        "force_quit",
        "unlock_phone",
        "send_to_clipboard",
        "sequence",
    }
    assert set(mcp.tools.keys()) == expected


def test_tool_registration_order_is_stable(registered) -> None:
    """Source order is wire order (per module docstring); LLM position
    bias means changing it can change agent behavior. Lock the sequence."""
    mcp, _ = registered

    assert list(mcp.tools.keys()) == [
        "peek",
        "screenshot",
        "tap",
        "double_tap",
        "long_press",
        "swipe",
        "home_screen",
        "go_back",
        "force_quit",
        "unlock_phone",
        "send_to_clipboard",
        "sequence",
    ]


def test_all_tools_disable_structured_output(registered) -> None:
    """An `Image` in a reply is unserializable by the SDK's structured-
    output path ("Unable to serialize unknown type") — every tool must
    register with structured_output=False so results go through the
    content-block conversion that handles Image."""
    mcp, _ = registered

    assert all(
        kw.get("structured_output") is False for kw in mcp.tool_kwargs.values()
    ), mcp.tool_kwargs


# ---------- peek / screenshot ----------


@pytest.mark.asyncio
async def test_peek_returns_image_and_listing(registered) -> None:
    mcp, pl = registered
    pl.peek.return_value = ViewResult(b"PEEK_JPG", "peek-listing", 105.0)

    out = await mcp.tools["peek"]()

    assert pl.peek.called
    assert len(out) == 2
    assert isinstance(out[0], ImageContent)
    assert base64.b64decode(out[0].data) == b"PEEK_JPG"
    assert out[0].mime_type == "image/jpeg"
    assert out[1] == "peek-listing"
    tools_mod.save_tool_call.assert_called_once_with(
        "peek",
        "peek-listing",
        b"PEEK_JPG",
    )


@pytest.mark.asyncio
async def test_screenshot_returns_image_and_listing(registered) -> None:
    mcp, pl = registered
    pl.screenshot.return_value = (b"SS_JPG", "ss-listing")

    out = await mcp.tools["screenshot"]()

    assert pl.screenshot.called
    assert len(out) == 2
    assert isinstance(out[0], ImageContent)
    assert base64.b64decode(out[0].data) == b"SS_JPG"
    assert out[0].mime_type == "image/jpeg"
    assert out[1] == "ss-listing"
    tools_mod.save_tool_call.assert_called_once_with(
        "screenshot",
        "ss-listing",
        b"SS_JPG",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["peek", "tap", "screenshot"])
async def test_observation_age_is_bound_to_selected_frame(
    registered, observation_blocks, name
) -> None:
    """Core time before capture does not age the returned frame; detection still does."""
    mcp, pl = registered
    blocks = observation_blocks()
    jpeg = base64.b64decode(blocks[0]["data"])
    listing = blocks[1]["text"]
    if name == "tap":
        pl.tap.return_value = GestureResult("Tapped", jpeg, listing, 105.0)
    elif name == "peek":
        pl.peek.return_value = ViewResult(jpeg, listing, 105.0)
    else:
        pl.screenshot.return_value = (jpeg, listing)
    args = ([0.1, 0.2, 0.3, 0.4],) if name == "tap" else ()
    result = await mcp.tools[name](*args)
    image = next(block for block in result if isinstance(block, ImageContent))
    metadata = image.meta[OBSERVATION_META]

    assert metadata["captured_at"] is None
    expected = None if name == "screenshot" else 105.0
    assert metadata["observed_after"] == expected
    assert base64.b64decode(image.data) == jpeg
    assert result[-1] == listing
    observation = read_observation(
        [
            _image_block(image),
            {"type": "text", "text": listing},
        ]
    )
    assert observation.observed_after == expected


@pytest.mark.asyncio
async def test_boundary_does_not_invent_missing_camera_timing(observation_blocks):
    original = observation_blocks()[0]
    metadata = original["_meta"][OBSERVATION_META]
    image = ImageContent(
        type="image",
        data=original["data"],
        mimeType="image/jpeg",
        _meta={OBSERVATION_META: metadata, "other": {"value": 1}},
    )

    @tools_mod._boundary
    async def camera_view():
        return [image]

    result = await camera_view()
    assert result[0].meta[OBSERVATION_META]["observed_after"] is None
    assert result[0].meta["other"] == {"value": 1}


# ---------- tap / double_tap / long_press ----------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "bbox", "hint"),
    [
        ("tap", [0.1, 0.1, 0.2, 0.2], tools_mod.HINT_VIEW_AFTER_TAP),
        ("double_tap", [0, 0, 1, 1], tools_mod.HINT_VIEW_AFTER_DOUBLE_TAP),
        ("long_press", [0, 0, 1, 1], tools_mod.HINT_VIEW_AFTER_LONG_PRESS),
    ],
)
async def test_press_dispatches_and_appends_hint(registered, name, bbox, hint) -> None:
    mcp, pl = registered
    method = getattr(pl, name)
    method.return_value = _gr("pressed")

    out = await mcp.tools[name](bbox)

    method.assert_called_once_with(bbox)
    _assert_view_reply(out, "pressed ", hint)


# ---------- swipe ----------


@pytest.mark.asyncio
async def test_swipe_dispatches_with_all_args(registered) -> None:
    mcp, pl = registered
    pl.swipe.return_value = _gr("swipe result")

    out = await mcp.tools["swipe"]([0, 0, 1, 1], "up", "l", "fast")

    pl.swipe.assert_called_once_with([0, 0, 1, 1], "up", "l", "fast")
    _assert_view_reply(out, "swipe result ", tools_mod.HINT_VIEW_AFTER_SWIPE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "size", "speed"),
    [
        ({"speed": "fast"}, "m", "fast"),
        ({"size": "l"}, "l", "medium"),
        ({}, "m", "medium"),
    ],
)
async def test_swipe_defaults(registered, options, size, speed) -> None:
    mcp, pl = registered
    pl.swipe.return_value = _gr("ok")
    bbox = [0, 0, 1, 1]

    await mcp.tools["swipe"](bbox, "down", **options)

    pl.swipe.assert_called_once_with(bbox, "down", size, speed)


# ---------- Navigation ----------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("home_screen", tools_mod.HINT_VIEW_AFTER_HOME),
        ("go_back", tools_mod.HINT_VIEW_AFTER_BACK),
        ("force_quit", tools_mod.HINT_VIEW_AFTER_FORCE_QUIT),
        ("unlock_phone", tools_mod.HINT_VIEW_AFTER_UNLOCK),
    ],
)
async def test_navigation_dispatches_and_appends_hint(registered, name, hint) -> None:
    mcp, pl = registered
    method = getattr(pl, name)
    method.return_value = _gr("navigated")

    out = await mcp.tools[name]()

    method.assert_called_once_with()
    _assert_view_reply(out, "navigated ", hint)


def test_unlock_docstring_quotes_the_current_passcode(registered) -> None:
    # Same contract class as the retry trigger above: the docstring
    # tells the agent (and the STUCK message tells the user) the literal
    # passcode, so a UNLOCK_PASSCODE change that skips the docstring
    # keeps steering everyone to the old code.
    from physiclaw.core.orchestration.gestures import UNLOCK_PASSCODE

    mcp, _ = registered
    doc = mcp.tools["unlock_phone"].__doc__ or ""
    assert UNLOCK_PASSCODE in doc


# ---------- send_to_clipboard ----------


@pytest.mark.asyncio
async def test_send_to_clipboard_dispatches_and_appends_hint(registered) -> None:
    mcp, pl = registered
    pl.send_to_clipboard.return_value = "clip result"

    out = await mcp.tools["send_to_clipboard"]("hello world")

    pl.send_to_clipboard.assert_called_once_with("hello world")
    assert out.startswith("clip result ")
    assert out.endswith(tools_mod.HINT_AFTER_CLIPBOARD)


# ---------- sequence ----------


@pytest.mark.asyncio
async def test_sequence_passes_actions_through(registered) -> None:
    mcp, pl = registered
    pl.sequence.return_value = _gr("seq ok")
    actions = [
        {"tool_name": "tap", "arg": [0, 0, 1, 1]},
        {"tool_name": "tap", "arg": [0, 0, 1, 1]},
    ]

    out = await mcp.tools["sequence"](actions)

    pl.sequence.assert_called_once_with(actions)
    # Hint sits on its own line after a result newline; view attached.
    assert out[0].endswith("\n" + tools_mod.HINT_VIEW_AFTER_SEQUENCE)
    assert isinstance(out[1], ImageContent)


@pytest.mark.asyncio
async def test_sequence_single_action(registered) -> None:
    mcp, pl = registered
    pl.sequence.return_value = _gr("ok")
    actions = [{"tool_name": "send_to_clipboard", "arg": "hi"}]

    await mcp.tools["sequence"](actions)

    pl.sequence.assert_called_once_with(actions)


@pytest.mark.asyncio
async def test_sequence_all_five_actions(registered) -> None:
    mcp, pl = registered
    pl.sequence.return_value = _gr("ok")
    actions = [{"tool_name": "tap", "arg": [0, 0, 1, 1]} for _ in range(5)]

    await mcp.tools["sequence"](actions)

    pl.sequence.assert_called_once_with(actions)


@pytest.mark.asyncio
async def test_gesture_without_view_falls_back_to_text(registered) -> None:
    # Camera/detector hiccup -> text-only reply routing the agent to peek.
    mcp, pl = registered
    pl.tap.return_value = _gr("tap result", with_view=False)

    out = await mcp.tools["tap"]([0.1, 0.1, 0.2, 0.2])

    assert isinstance(out, str)
    assert out.startswith("tap result ")
    assert out.endswith(tools_mod.NO_VIEW_FALLBACK)
    assert tools_mod.HINT_VIEW_AFTER_TAP not in out


# ---------- Error propagation ----------


@pytest.mark.asyncio
async def test_tap_propagates_hardware_error(registered) -> None:
    """A declared rig failure crosses the boundary as `ToolError` with its
    text intact: the SDK forwards that text, and the engine reads it."""
    mcp, pl = registered
    pl.tap.side_effect = RuntimeError("stylus offline")

    with pytest.raises(ToolError, match=r"^stylus offline$"):
        await mcp.tools["tap"]([0, 0, 1, 1])


@pytest.mark.asyncio
async def test_peek_propagates_camera_error(registered) -> None:
    mcp, pl = registered
    pl.peek.side_effect = RuntimeError("camera busy")

    with pytest.raises(ToolError, match=r"^camera busy$"):
        await mcp.tools["peek"]()


@pytest.mark.asyncio
async def test_screenshot_propagates_timeout_error(registered) -> None:
    mcp, pl = registered
    pl.screenshot.side_effect = TimeoutError("upload timed out")

    with pytest.raises(ToolError, match=r"^upload timed out$"):
        await mcp.tools["screenshot"]()


@pytest.mark.asyncio
async def test_sequence_propagates_mid_flight_failure(registered) -> None:
    """`sequence` docstring promises stop-at-first-failure, no rollback.
    The orchestrator's exception text must reach the caller verbatim."""
    mcp, pl = registered
    pl.sequence.side_effect = ValueError("step 2: arm jammed")

    with pytest.raises(ToolError, match=r"^step 2: arm jammed$"):
        await mcp.tools["sequence"](
            {"tool_name": "tap", "arg": [0, 0, 1, 1]},
        )


@pytest.mark.asyncio
async def test_send_to_clipboard_propagates_bridge_error(registered) -> None:
    mcp, pl = registered
    pl.send_to_clipboard.side_effect = ConnectionError("bridge gone")

    with pytest.raises(ToolError, match=r"^bridge gone$"):
        await mcp.tools["send_to_clipboard"]("x")


# ---------- real MCPServer serialization (regression) ----------
#
# The FakeMcp harness above calls tool functions directly, bypassing
# MCPServer's result conversion — which is exactly where a `list | str`
# return annotation once made the SDK build a structured-output model
# and choke on `Image` ("Unable to serialize unknown type"). These tests
# push gesture/view replies through a REAL MCPServer instance.


@pytest.fixture
def real():
    """A real `MCPServer` with every tool registered over a mock rig."""
    mcp = MCPServer("t")
    pl = MagicMock()
    pl.enabled_detectors = KINDS
    tools_mod.register(mcp, pl)
    return mcp, pl


async def test_detector_selection_is_absent_from_all_tool_schemas(real):
    mcp, _ = real
    schemas = {tool.name: tool.input_schema for tool in await mcp.list_tools()}
    assert schemas.keys() >= CAMERA_VIEW_TOOLS
    assert all("detect" not in schema["properties"] for schema in schemas.values())
    assert schemas["peek"]["properties"] == {}


@pytest.mark.asyncio
async def test_real_mcpserver_serializes_gesture_reply(real) -> None:
    mcp, pl = real
    pl.tap.return_value = _gr("Tapped at bbox [...] | screen: changed")

    blocks = (await mcp.call_tool("tap", {"bbox": [0.1, 0.1, 0.2, 0.2]})).content

    assert isinstance(blocks[0], TextContent)
    assert blocks[0].text.startswith("Tapped at bbox")
    assert isinstance(blocks[1], ImageContent)
    assert isinstance(blocks[2], TextContent)


@pytest.mark.parametrize(
    "tool,args",
    [
        ("peek", {}),
        ("tap", {"bbox": [0, 0, 1, 1]}),
        ("screenshot", {}),
    ],
)
async def test_real_mcp_image_only_mode_skips_listing_and_preserves_metadata(
    real, observation_blocks, tool, args
):
    mcp, pl = real
    jpeg = base64.b64decode(observation_blocks()[0]["data"])
    method = getattr(pl, tool)
    pl.enabled_detectors = ()
    if tool == "screenshot":
        method.return_value = (jpeg, None)
    elif tool == "peek":
        method.return_value = ViewResult(jpeg, None, 123.0, "soft frame", detect=())
    else:
        method.return_value = GestureResult(
            "Done | screen: changed", jpeg, None, 123.0, "soft frame", detect=()
        )
    blocks = (await mcp.call_tool(tool, args)).content
    assert method.call_args.kwargs == {}
    if tool == "tap":
        assert [b.type for b in blocks] == ["text", "image"]
        assert blocks[0].text == "Done | screen: changed"
    else:
        assert [b.type for b in blocks] == ["image"]
    image = blocks[-1]
    view = read_observation([_image_block(image)])
    assert view.detect == () and view.elements == ()
    assert view.frame.data == jpeg
    assert view.quality_warning == (None if tool == "screenshot" else "soft frame")
    assert view.observed_after == (None if tool == "screenshot" else 123.0)


@pytest.mark.asyncio
async def test_real_mcpserver_serializes_text_fallback_and_view_tools(real) -> None:
    mcp, pl = real
    pl.go_back.return_value = _gr("Went back", with_view=False)
    pl.peek.return_value = ViewResult(b"PEEK_JPG", "peek-listing", 105.0)

    fallback = (await mcp.call_tool("go_back", {})).content
    assert isinstance(fallback[0], TextContent)
    assert tools_mod.NO_VIEW_FALLBACK in fallback[0].text

    view = (await mcp.call_tool("peek", {})).content
    assert isinstance(view[0], ImageContent)
    assert isinstance(view[1], TextContent)


@pytest.mark.asyncio
async def test_real_mcpserver_forwards_tool_failure_text(real) -> None:
    """A declared rig failure crosses the wire verbatim, not as the SDK's
    masked "Error executing tool tap"."""
    mcp, pl = real
    pl.tap.side_effect = RuntimeError("stylus offline")

    with pytest.raises(ToolError, match=r"stylus offline$") as exc:
        await mcp.call_tool("tap", {"bbox": [0.1, 0.1, 0.2, 0.2]})
    assert not isinstance(exc.value, UnexpectedToolError)


@pytest.mark.asyncio
async def test_real_mcpserver_keeps_a_crash_masked(real) -> None:
    """A bug outside the declared failure types keeps the SDK's masking."""
    mcp, pl = real
    pl.tap.side_effect = AttributeError("'NoneType' object has no attribute 'x'")

    with pytest.raises(UnexpectedToolError) as exc:
        await mcp.call_tool("tap", {"bbox": [0.1, 0.1, 0.2, 0.2]})
    assert "NoneType" not in str(exc.value)


@pytest.mark.parametrize("coordinate", [False, "0.1"])
async def test_regression_mcp_rejects_non_numeric_bbox_before_gesture(real, coordinate):
    mcp, pl = real
    pl.tap.return_value = _gr("Tapped")

    with pytest.raises(ToolError):
        await mcp.call_tool("tap", {"bbox": [coordinate, 0.1, 0.2, 0.2]})

    pl.tap.assert_not_called()
