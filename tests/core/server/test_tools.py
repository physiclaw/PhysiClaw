"""Check tool dispatch directly and verify schemas and replies through MCP."""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable
from unittest.mock import MagicMock, Mock

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import ImageContent, TextContent

from physiclaw.common.gesture_vocab import (
    CAMERA_VIEW_TOOLS,
    GESTURE_TOOLS,
    SWIPE_FIELDS,
)
from physiclaw.common.listing import KINDS, LISTING_HEADER
from physiclaw.common.mcp_blocks import McpImage
from physiclaw.contract.observation import read_observation
from physiclaw.core.orchestration import GestureResult, ViewResult
from physiclaw.core.server import tools
from physiclaw.core.server.mcp import CLIPBOARD_HINT, GESTURE_HINTS, NO_VIEW_FALLBACK

# ---------- Fake MCP ----------


class FakeMcp:
    """Record the decorated coroutines for direct dispatch tests."""

    save_tool_call: Mock

    def __init__(self) -> None:
        self.tools: dict[str, Callable[..., Awaitable[object]]] = {}
        self.tool_kwargs: dict[str, dict[str, object]] = {}

    def tool(self, **kwargs):
        def deco(fn):
            self.tools[fn.__name__] = fn
            self.tool_kwargs[fn.__name__] = kwargs
            return fn

        return deco


# ---------- helpers ----------


@pytest.fixture
def registered(mocker):
    """Register the real tool functions against a mock phone."""
    mcp = FakeMcp()
    pl = MagicMock()
    pl.enabled_detectors = KINDS
    mcp.save_tool_call = mocker.patch("physiclaw.common.dumps.save_tool_call")
    tools.register(MagicMock(tool=mcp.tool), pl)
    return mcp, pl


def _gr(text: str, *, with_view: bool = True):
    if with_view:
        return GestureResult(text=text, jpeg=b"VIEW", listing="LISTING")
    return GestureResult(text=text)


def _image_block(image: ImageContent) -> McpImage:
    assert image.meta is not None
    return {
        "type": "image",
        "data": image.data,
        "mime_type": image.mime_type,
        "_meta": image.meta,
    }


def _assert_view_reply(out, prefix: str, hint: str) -> None:
    assert isinstance(out, list) and len(out) == 3
    assert out[0].startswith(prefix)
    assert out[0].endswith(hint)
    assert isinstance(out[1], ImageContent)
    assert base64.b64decode(out[1].data) == b"VIEW"
    assert out[2] == "LISTING"


# ---------- Registration ----------


def test_tool_registration_order_is_stable(registered) -> None:
    mcp, _ = registered
    assert list(mcp.tools) == [
        "peek",
        "screenshot",
        "frame",
        "stream",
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


def test_every_gesture_has_a_view_hint() -> None:
    assert GESTURE_HINTS.keys() == GESTURE_TOOLS


def test_only_the_video_descriptor_uses_structured_output(registered) -> None:
    """The SDK must route images through its content-block conversion."""
    mcp, _ = registered
    for name, kwargs in mcp.tool_kwargs.items():
        assert kwargs["structured_output"] is (name == "stream")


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
    mcp.save_tool_call.assert_called_once_with(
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
    mcp.save_tool_call.assert_called_once_with(
        "screenshot",
        "ss-listing",
        b"SS_JPG",
    )


# ---------- tap / double_tap / long_press ----------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "bbox"),
    [
        ("tap", [0.1, 0.1, 0.2, 0.2]),
        ("double_tap", [0, 0, 1, 1]),
        ("long_press", [0, 0, 1, 1]),
    ],
)
async def test_press_dispatches_and_appends_hint(registered, name, bbox) -> None:
    mcp, pl = registered
    method = getattr(pl, name)
    method.return_value = _gr("pressed")

    out = await mcp.tools[name](bbox)

    method.assert_called_once_with(bbox, observe="peek")
    _assert_view_reply(out, "pressed ", GESTURE_HINTS[name])


# ---------- swipe ----------


@pytest.mark.asyncio
async def test_swipe_dispatches_with_all_args(registered) -> None:
    mcp, pl = registered
    pl.swipe.return_value = _gr("swipe result")

    out = await mcp.tools["swipe"]([0, 0, 1, 1], "up", "l", "fast")

    pl.swipe.assert_called_once_with([0, 0, 1, 1], "up", "l", "fast", observe="peek")
    _assert_view_reply(out, "swipe result ", GESTURE_HINTS["swipe"])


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

    pl.swipe.assert_called_once_with(bbox, "down", size, speed, observe="peek")


# ---------- Navigation ----------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", ["home_screen", "go_back", "force_quit", "unlock_phone"]
)
async def test_navigation_dispatches_and_appends_hint(registered, name) -> None:
    mcp, pl = registered
    method = getattr(pl, name)
    method.return_value = _gr("navigated")

    out = await mcp.tools[name]()

    method.assert_called_once_with(observe="peek")
    _assert_view_reply(out, "navigated ", GESTURE_HINTS[name])


def test_unlock_docstring_quotes_the_current_passcode(registered) -> None:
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
    assert out.endswith(CLIPBOARD_HINT)


# ---------- sequence ----------


@pytest.mark.parametrize("count", [2, 5])
async def test_sequence_returns_one_view_after_all_steps(real, count) -> None:
    mcp, pl = real
    pl.sequence.return_value = _gr("seq ok")
    actions = [{"tool_name": "tap", "arg": [0, 0, 1, 1]} for _ in range(count)]

    reply = await mcp.call_tool("sequence", {"actions": actions})

    pl.sequence.assert_called_once_with(actions, observe="peek")
    receipt, image, listing = reply.content
    assert receipt.text == "seq ok\n— the attached view follows the last attempted step"
    assert isinstance(image, ImageContent)
    assert listing.text == "LISTING"


@pytest.mark.parametrize("count", [1, 6])
async def test_sequence_rejects_invalid_step_count_before_motion(real, count) -> None:
    mcp, pl = real
    actions = [{"tool_name": "tap", "arg": [0, 0, 1, 1]} for _ in range(count)]

    with pytest.raises(ToolError, match="actions"):
        await mcp.call_tool("sequence", {"actions": actions})

    pl.sequence.assert_not_called()


@pytest.mark.asyncio
async def test_gesture_without_view_falls_back_to_text(registered) -> None:
    mcp, pl = registered
    pl.tap.return_value = _gr("tap result", with_view=False)

    out = await mcp.tools["tap"]([0.1, 0.1, 0.2, 0.2])

    assert isinstance(out, str)
    assert out.startswith("tap result ")
    assert out.endswith(NO_VIEW_FALLBACK)
    assert GESTURE_HINTS["tap"] not in out


# ---------- Error propagation ----------


@pytest.mark.asyncio
async def test_tap_propagates_hardware_error(registered) -> None:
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
async def test_sequence_propagates_orchestrator_error(registered) -> None:
    mcp, pl = registered
    pl.sequence.side_effect = ValueError("step 2: arm jammed")
    actions = [{"tool_name": "tap", "arg": [0, 0, 1, 1]} for _ in range(2)]

    with pytest.raises(ToolError, match=r"^step 2: arm jammed$"):
        await mcp.tools["sequence"](actions)


@pytest.mark.asyncio
async def test_send_to_clipboard_propagates_bridge_error(registered) -> None:
    mcp, pl = registered
    pl.send_to_clipboard.side_effect = ConnectionError("bridge gone")

    with pytest.raises(ToolError, match=r"^bridge gone$"):
        await mcp.tools["send_to_clipboard"]("x")


@pytest.fixture
def real():
    """Exercise SDK serialization with a mock phone."""
    mcp = MCPServer("t")
    pl = MagicMock()
    pl.enabled_detectors = KINDS
    tools.register(MagicMock(tool=mcp.tool), pl)
    return mcp, pl


def test_detector_selection_is_absent_from_all_tool_schemas(mcp_schemas):
    schemas = {t["name"]: t["input_schema"] for t in mcp_schemas}
    assert schemas.keys() >= CAMERA_VIEW_TOOLS
    assert all("detect" not in schema["properties"] for schema in schemas.values())
    assert schemas["peek"]["properties"] == {}


@pytest.mark.parametrize("tool", ["peek", "frame"])
@pytest.mark.parametrize("jpeg", [None, b""], ids=["missing", "empty"])
async def test_view_tool_rejects_missing_image(real, jpeg, tool) -> None:
    mcp, pl = real
    pl.peek.return_value = ViewResult(jpeg, LISTING_HEADER)
    pl.frame.return_value = jpeg

    with pytest.raises(ToolError, match="incomplete screen view"):
        await mcp.call_tool(tool, {})


@pytest.mark.asyncio
async def test_real_mcpserver_serializes_gesture_reply(real) -> None:
    mcp, pl = real
    pl.tap.return_value = _gr("Tapped at bbox [...] | screen: changed")

    blocks = (await mcp.call_tool("tap", {"bbox": [0.1, 0.1, 0.2, 0.2]})).content

    assert isinstance(blocks[0], TextContent)
    assert blocks[0].text.startswith("Tapped at bbox")
    assert isinstance(blocks[1], ImageContent)
    assert isinstance(blocks[2], TextContent)


@pytest.mark.parametrize("tool", ["peek", "tap", "screenshot"])
@pytest.mark.parametrize("detect", [(), KINDS], ids=["disabled", "enabled"])
async def test_mcp_views_bind_listing_and_capture_time(
    real, observation_blocks, tool, detect
):
    mcp, pl = real
    sample_image, sample_listing = observation_blocks()
    jpeg = base64.b64decode(sample_image["data"])
    listing = sample_listing["text"] if detect else LISTING_HEADER
    method = getattr(pl, tool)
    pl.enabled_detectors = detect
    if tool == "screenshot":
        method.return_value = (jpeg, listing)
    elif tool == "peek":
        method.return_value = ViewResult(
            jpeg, listing, 123.0, "soft frame", detect=detect
        )
    else:
        method.return_value = GestureResult(
            "Done | screen: changed", jpeg, listing, 123.0, "soft frame", detect=detect
        )
    args = {"bbox": [0, 0, 1, 1]} if tool == "tap" else {}
    blocks = (await mcp.call_tool(tool, args)).content
    assert method.call_args.kwargs == ({"observe": "peek"} if tool == "tap" else {})
    if tool == "tap":
        assert blocks[0].text == f"Done | screen: changed {GESTURE_HINTS['tap']}"
        blocks = blocks[1:]
    if tool == "peek":
        assert blocks[-1].text == "soft frame"
        blocks = blocks[:-1]
    assert [b.type for b in blocks] == ["image", "text"]
    image, text = blocks
    assert text.text == listing
    view = read_observation([_image_block(image), {"type": "text", "text": text.text}])
    assert view is not None
    assert view.detect == detect
    assert len(view.elements) == (2 if detect else 0)
    assert view.frame.data == jpeg
    assert view.captured_at is None
    assert view.quality_warning == (None if tool == "screenshot" else "soft frame")
    assert view.observed_after == (None if tool == "screenshot" else 123.0)


@pytest.mark.asyncio
async def test_real_mcpserver_serializes_text_fallback_and_view_tools(real) -> None:
    mcp, pl = real
    pl.go_back.return_value = _gr("Swiped right from the left edge", with_view=False)
    pl.peek.return_value = ViewResult(b"PEEK_JPG", "peek-listing", 105.0)

    fallback = (await mcp.call_tool("go_back", {})).content
    assert isinstance(fallback[0], TextContent)
    assert fallback[0].text.startswith("Swiped right from the left edge")
    assert NO_VIEW_FALLBACK in fallback[0].text

    view = (await mcp.call_tool("peek", {})).content
    assert isinstance(view[0], ImageContent)
    assert isinstance(view[1], TextContent)


@pytest.mark.asyncio
async def test_real_mcpserver_forwards_tool_failure_text(real) -> None:
    mcp, pl = real
    pl.tap.side_effect = RuntimeError("stylus offline")

    with pytest.raises(ToolError, match=r"stylus offline$") as exc:
        await mcp.call_tool("tap", {"bbox": [0.1, 0.1, 0.2, 0.2]})
    assert not isinstance(exc.value, UnexpectedToolError)


@pytest.mark.asyncio
async def test_real_mcpserver_keeps_a_crash_masked(real) -> None:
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


def test_gestures_share_one_optional_observation_schema(mcp_schemas):
    schemas = {t["name"]: t["input_schema"] for t in mcp_schemas}
    mode = schemas["tap"]["properties"]["observe"]

    assert set(schemas["swipe"]["properties"]) == {*SWIPE_FIELDS, "observe"}
    assert mode["default"] == "peek"
    assert mode["enum"] == ["peek", "frame", "none"]
    assert all(f"`{name}`" in mode["description"] for name in mode["enum"])
    for name, schema in schemas.items():
        props = schema["properties"]
        assert not (props.keys() & {"if_frame", "if_revision", "max_age_ms"})
        if name in GESTURE_TOOLS:
            assert props["observe"] == mode
            assert "observe" not in schema.get("required", [])
        else:
            assert "observe" not in props


@pytest.mark.parametrize("observe", ["", "video", "Peek", False, None])
async def test_invalid_observation_never_reaches_the_rig(real, observe):
    mcp, pl = real
    with pytest.raises(ToolError, match="observe"):
        await mcp.call_tool("tap", {"bbox": [0, 0, 1, 1], "observe": observe})
    pl.tap.assert_not_called()


async def test_frame_is_one_plain_jpeg_without_an_element_listing(real, mocker):
    mcp, pl = real
    save = mocker.patch("physiclaw.common.dumps.save_tool_call")
    pl.frame.return_value = b"FRAME"
    blocks = (await mcp.call_tool("frame", {})).content
    assert len(blocks) == 1
    image = blocks[0]
    assert isinstance(image, ImageContent)
    assert image.mime_type == "image/jpeg"
    assert base64.b64decode(image.data) == b"FRAME"
    assert image.meta is None
    save.assert_not_called()
    pl.peek.assert_not_called()


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("tap", {"bbox": [0, 0, 1, 1]}),
        ("double_tap", {"bbox": [0, 0, 1, 1]}),
        ("long_press", {"bbox": [0, 0, 1, 1]}),
        ("swipe", {"bbox": [0, 0, 1, 1], "direction": "up"}),
        ("go_back", {}),
        ("home_screen", {}),
        ("force_quit", {}),
        ("unlock_phone", {}),
        ("sequence", {"actions": [{"tool_name": "tap", "arg": [0, 0, 1, 1]}] * 2}),
    ],
)
@pytest.mark.parametrize("observe", ["none", "frame"])
async def test_lightweight_replies_never_claim_annotated_evidence(
    real, mocker, name, args, observe
):
    mcp, pl = real
    save = mocker.patch("physiclaw.common.dumps.save_tool_call")
    method = getattr(pl, name)
    method.return_value = GestureResult(
        "Done", jpeg=b"JPEG" if observe == "frame" else None, detect=()
    )

    blocks = (await mcp.call_tool(name, {**args, "observe": observe})).content

    method.assert_called_once()
    assert method.call_args.kwargs == {"observe": observe}
    assert isinstance(blocks[0], TextContent)
    assert blocks[0].text == "Done"
    if observe == "none":
        assert len(blocks) == 1
    else:
        assert len(blocks) == 2
        image = blocks[1]
        assert isinstance(image, ImageContent)
        assert base64.b64decode(image.data) == b"JPEG"
        assert image.meta is None
    save.assert_not_called()


@pytest.mark.parametrize("jpeg", [None, b""], ids=["missing", "empty"])
async def test_missing_frame_retains_action_result_and_requests_only_a_view(real, jpeg):
    mcp, pl = real
    pl.tap.return_value = GestureResult("Tapped", jpeg=jpeg, detect=())
    result = await mcp.call_tool("tap", {"bbox": [0, 0, 1, 1], "observe": "frame"})
    assert not result.is_error
    [text] = result.content
    assert isinstance(text, TextContent)
    assert text.text.startswith("Tapped")
    assert "call `frame`" in text.text
    pl.tap.assert_called_once()
