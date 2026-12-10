"""Tests for `physiclaw.provider.chat.anthropic_compat`.

The provider uses Anthropic's `AsyncAnthropic` SDK directly, so tests
mock the SDK methods rather than HTTP. A small `_TestAnthropic`
subclass declares PROVIDER_ID/BASE_URL to unblock construction; an
autouse fixture injects ANTHROPIC_API_KEY.

Anthropic SDK exception classes (`APIConnectionError`, `APIStatusError`,
etc.) are real classes and constructed with synthetic
`httpx.Request`/`Response` objects so error-mapping branches work.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from anthropic.types import Message as AnthropicMessage

from physiclaw.common.provider_errors import (
    ProviderPermanentError,
    ProviderTransientError,
)
from physiclaw.contract.dto import (
    AssistantMessage,
    FinishReason,
    ImageBlock,
    Message,
    OutputResultMessage,
    SystemMessage,
    TextBlock,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from physiclaw.contract.turn import TurnMetadata
from physiclaw.provider.chat.anthropic_compat import (
    _DEFAULT_MAX_TOKENS,
    _STOP_REASON_MAP,
    AnthropicCacheMarkers,
    AnthropicCompatibleProvider,
    _assistant_blocks,
    _content_to_anthropic,
    _extract_system_text,
    _from_anthropic_response,
    _parse_anthropic_usage,
    _tool_to_anthropic,
)
from physiclaw.provider.chat.history import EPHEMERAL_CACHE_CONTROL
from tests.support.assertions import expect_type
from tests.support.provider_responses import decode_object

# ---------- a concrete subclass for testing ----------


class _TestAnthropic(AnthropicCompatibleProvider):
    PROVIDER_ID = "anthropic_test"
    BASE_URL = "https://api.anthropic.test/v1"

    @property
    def create_mock(self) -> AsyncMock:
        return expect_type(self._client.messages.create, AsyncMock)


@pytest.fixture(autouse=True)
def _stub_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_TEST_API_KEY", "sk-test")


@pytest.fixture
def provider(mocker) -> _TestAnthropic:
    """Provider with a mocked AsyncAnthropic client (no real network)."""
    fake_client = mocker.MagicMock()
    fake_client.close = mocker.AsyncMock()
    fake_client.messages.create = mocker.AsyncMock()
    mocker.patch("anthropic.AsyncAnthropic", return_value=fake_client)
    return _TestAnthropic(model="claude-test")


# ---------- module constants ----------


def test_default_max_tokens_pinned() -> None:
    assert _DEFAULT_MAX_TOKENS == 8192


@pytest.mark.parametrize(
    "stop_raw, expected",
    [
        ("end_turn", FinishReason.STOP),
        ("stop_sequence", FinishReason.STOP),
        ("max_tokens", FinishReason.LENGTH),
        ("tool_use", FinishReason.TOOL_CALLS),
    ],
)
def test_stop_reason_map_pinned(stop_raw: str, expected: FinishReason) -> None:
    assert _STOP_REASON_MAP[stop_raw] == expected


# ---------- _build_client / aclose / list_models ----------


def test_build_client_uses_async_anthropic_sdk(mocker) -> None:
    fake = mocker.patch("anthropic.AsyncAnthropic")

    _TestAnthropic(model="m", base_url="https://override")

    fake.assert_called_once()
    kwargs = fake.call_args.kwargs
    assert kwargs["api_key"] == "sk-test"
    assert kwargs["base_url"] == "https://override"
    assert kwargs["max_retries"] == 0


def test_build_client_applies_config_base_url_override(mocker) -> None:
    fake = mocker.patch("anthropic.AsyncAnthropic")
    mocker.patch(
        "physiclaw.common.model_ref.provider_base_url_override",
        return_value="https://corp-proxy/anthropic",
    )

    _TestAnthropic(model="m")

    assert fake.call_args.kwargs["base_url"] == "https://corp-proxy/anthropic"


def test_build_client_default_base_url_is_sdk_default_not_class_attr(mocker) -> None:
    """The class BASE_URL carries a `/v1` suffix (base-class non-empty
    check only) and the SDK appends `/v1/...` itself — the default must
    stay None so the SDK uses its own endpoint, never the class attr."""
    fake = mocker.patch("anthropic.AsyncAnthropic")
    mocker.patch(
        "physiclaw.common.model_ref.provider_base_url_override", return_value=None
    )

    _TestAnthropic(model="m")

    assert fake.call_args.kwargs["base_url"] is None


@pytest.mark.asyncio
async def test_aclose_calls_sdk_close_not_aclose(provider: _TestAnthropic) -> None:
    await provider.aclose()

    assert isinstance(provider._client.close, AsyncMock)
    provider._client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_models_normalizes_each_entry(
    provider: _TestAnthropic, mocker
) -> None:
    entries = [
        mocker.MagicMock(
            id="claude-opus-4-7",
            display_name="Claude Opus 4.7",
            created_at="2026-01-01",
        ),
        mocker.MagicMock(
            id="claude-sonnet-4-6",
            display_name="Claude Sonnet 4.6",
            created_at="2025-09-01",
        ),
    ]

    # The SDK returns an async paginator directly from a synchronous call.
    async def _paginator():
        for m in entries:
            yield m

    list_models = mocker.Mock(return_value=_paginator())
    mocker.patch.object(provider._client.models, "list", list_models)

    out = await provider.list_models()

    list_models.assert_called_once_with(limit=100)
    assert out == [
        {
            "id": "claude-opus-4-7",
            "display_name": "Claude Opus 4.7",
            "created_at": "2026-01-01",
        },
        {
            "id": "claude-sonnet-4-6",
            "display_name": "Claude Sonnet 4.6",
            "created_at": "2025-09-01",
        },
    ]


# ---------- _encode_message ----------


def test_encode_system_message_returns_none(provider: _TestAnthropic) -> None:
    # System rides outside the messages array — `_encode_message` skips it.
    assert provider._encode_message(SystemMessage(content="sys")) is None


def test_encode_user_message_with_string_content(provider: _TestAnthropic) -> None:
    out = provider._encode_message(UserMessage(content="hi"))

    assert out == {"role": "user", "content": "hi"}


def test_encode_user_message_with_block_list(provider: _TestAnthropic) -> None:
    out = provider._encode_message(
        UserMessage(
            content=[
                TextBlock(text="caption"),
                ImageBlock(media_type="image/png", data_b64="aGk="),
            ]
        )
    )

    assert out is not None
    assert out["role"] == "user"
    assert isinstance(out["content"], list)
    assert out["content"][0] == {"type": "text", "text": "caption"}
    assert out["content"][1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
    }


def test_encode_assistant_message_text_only(provider: _TestAnthropic) -> None:
    out = provider._encode_message(
        AssistantMessage(
            content="hello", tool_calls=[], finish_reason=FinishReason.STOP
        )
    )

    assert out == {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}


def test_encode_assistant_message_with_tool_calls(provider: _TestAnthropic) -> None:
    out = provider._encode_message(
        AssistantMessage(
            content="thinking",
            tool_calls=[ToolCall(id="t1", name="tap", arguments={"x": 0.5})],
            finish_reason=FinishReason.TOOL_CALLS,
        )
    )

    assert out is not None
    blocks = out["content"]
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "thinking"}
    assert blocks[1] == {
        "type": "tool_use",
        "id": "t1",
        "name": "tap",
        "input": {"x": 0.5},
    }


def test_encode_tool_result_message_wraps_in_tool_result_block(
    provider: _TestAnthropic,
) -> None:
    out = provider._encode_message(ToolResultMessage(tool_call_id="t1", content="ok"))

    assert out == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
    }


def test_encode_unknown_message_type_returns_none_with_warning(
    provider: _TestAnthropic, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    class _Weird:
        pass

    with caplog.at_level(
        logging.DEBUG, logger="physiclaw.provider.chat.anthropic_compat"
    ):
        out = provider._encode_message(_Weird())  # type: ignore[arg-type]

    assert out is None
    assert any(
        r.getMessage().startswith("anthropic: dropping unknown message type")
        for r in caplog.records
    )


# ---------- CACHE_MARKERS factory ----------


def test_cache_markers_factory_is_anthropic_shape() -> None:
    assert isinstance(AnthropicCompatibleProvider.CACHE_MARKERS, AnthropicCacheMarkers)


def test_cache_markers_mark_stub_attaches_ephemeral_cache_control_to_inner_block(
    provider: _TestAnthropic,
) -> None:
    entry: dict[str, object] = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "stale"}],
    }

    out = provider.CACHE_MARKERS.mark_stub(entry)

    assert isinstance(out["content"], list)
    assert out["content"][0]["cache_control"] == EPHEMERAL_CACHE_CONTROL
    # Original entry untouched (shallow copy).
    assert isinstance(entry["content"], list)
    assert "cache_control" not in entry["content"][0]


def test_cache_markers_mark_system_is_identity() -> None:
    # System rides outside the messages array — marked in chat(), not here.
    entry: dict[str, object] = {"role": "system", "content": "sys"}

    assert AnthropicCacheMarkers().mark_system(entry) is entry


def test_cache_markers_mark_tail_attaches_ephemeral_cache_control_to_inner_block(
    provider: _TestAnthropic,
) -> None:
    entry: dict[str, object] = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t9", "content": "live"}],
    }

    out = provider.CACHE_MARKERS.mark_tail(entry)

    assert isinstance(out["content"], list)
    assert out["content"][0]["cache_control"] == EPHEMERAL_CACHE_CONTROL
    # Original entry untouched (shallow copy).
    assert isinstance(entry["content"], list)
    assert "cache_control" not in entry["content"][0]


def test_native_output_feedback_preserves_all_blocks_at_cache_boundary(provider):
    receipt = OutputResultMessage(
        AssistantMessage("{}", [], FinishReason.STOP),
        [ImageBlock("image/jpeg", "YQ=="), TextBlock("OCR")],
    )

    blocks = provider.serialize_history([receipt])[0]["content"]

    assert [part["type"] for part in blocks] == ["text", "image", "text"]
    assert blocks[-1]["text"] == "OCR"
    assert blocks[-1]["cache_control"] == EPHEMERAL_CACHE_CONTROL


def test_serialize_history_marks_stub_plus_dual_moving_tails(
    provider: _TestAnthropic,
) -> None:
    history: list[Message] = [
        ToolResultMessage(tool_call_id="t1", content="stale", is_superseded=True),
        ToolResultMessage(tool_call_id="note_2", content="noted"),
        ToolResultMessage(
            tool_call_id="peek_2",
            content=[
                TextBlock(text="listing"),
                ImageBlock(media_type="image/jpeg", data_b64="QUJD"),
            ],
        ),
        UserMessage(content="<plan>volatile tail</plan>"),
    ]

    out = provider.serialize_history(history)

    # stub + pre-view + last-result: 3 message breakpoints (system is
    # the 4th, on the payload) — Anthropic's limit exactly.
    assert isinstance(out[0]["content"], list)
    assert out[0]["content"][0]["cache_control"] == EPHEMERAL_CACHE_CONTROL  # stub
    assert isinstance(out[1]["content"], list)
    assert out[1]["content"][0]["cache_control"] == EPHEMERAL_CACHE_CONTROL  # pre-view
    assert isinstance(out[2]["content"], list)
    assert out[2]["content"][0]["cache_control"] == EPHEMERAL_CACHE_CONTROL  # last
    # The volatile plan tail is never marked.
    assert "cache_control" not in str(out[3])


def test_tail_anchor_moves_forward_with_byte_stable_old_entry(
    provider: _TestAnthropic,
) -> None:
    """When the next turn's tool result takes the tail anchor, the
    previous tail must serialize byte-identically minus the
    `cache_control` key — same contract as the stub anchor, so the
    cached prefix through it still matches."""
    r1 = ToolResultMessage(tool_call_id="t1", content="turn one")
    r2 = ToolResultMessage(tool_call_id="t2", content="turn two")

    as_tail = provider.serialize_history([r1])[0]
    after_move = provider.serialize_history([r1, r2])[0]

    assert isinstance(as_tail["content"], list)
    stripped = {
        **as_tail,
        "content": [
            {k: v for k, v in b.items() if k != "cache_control"}
            for b in as_tail["content"]
        ],
    }
    assert stripped == after_move


# ---------- chat: payload construction ----------


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", [None, 0, 2])
async def test_chat_constructs_payload_with_model_max_tokens_messages(
    provider: _TestAnthropic, mocker, turn
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hi", id=None)],
        stop_reason="end_turn",
        usage=None,
        model_dump=lambda: {"id": "m1"},
    )
    provider.create_mock.return_value = fake_resp

    history = [UserMessage(content="ping")]
    metadata = (
        TurnMetadata("session", turn, None, 300 - turn) if turn is not None else None
    )
    await provider.chat(history, tools=[], metadata=metadata)

    payload = provider.create_mock.call_args.kwargs
    assert payload["model"] == "claude-test"
    assert payload["max_tokens"] == _DEFAULT_MAX_TOKENS
    assert payload["messages"] == provider.serialize_history(history, metadata=metadata)
    assert history == [UserMessage(content="ping")]
    if metadata is None:
        assert payload["messages"] == [{"role": "user", "content": "ping"}]
    else:
        import json

        assert payload["messages"][:-1] == [{"role": "user", "content": "ping"}]
        tail = payload["messages"][-1]
        assert tail["role"] == "user"
        assert json.loads(
            tail["content"]
            .removeprefix("<turn_metadata>")
            .removesuffix("</turn_metadata>")
        ) == {
            "session_id": "session",
            "turn": turn,
            "deadline": None,
            "turns_remaining": 300 - turn,
        }
    assert "metadata" not in payload


@pytest.mark.asyncio
async def test_chat_payload_includes_system_with_cache_control_when_present(
    provider: _TestAnthropic,
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="OK")],
        stop_reason="end_turn",
        usage=None,
        model_dump=dict,
    )
    provider.create_mock.return_value = fake_resp

    await provider.chat(
        [SystemMessage(content="be helpful"), UserMessage(content="hi")],
        tools=[],
    )

    payload = provider.create_mock.call_args.kwargs
    assert payload["system"] == [
        {
            "type": "text",
            "text": "be helpful",
            "cache_control": EPHEMERAL_CACHE_CONTROL,
        }
    ]


@pytest.mark.asyncio
async def test_chat_payload_omits_system_when_no_system_messages(
    provider: _TestAnthropic,
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="OK")],
        stop_reason="end_turn",
        usage=None,
        model_dump=dict,
    )
    provider.create_mock.return_value = fake_resp

    await provider.chat([UserMessage(content="hi")], tools=[])

    payload = provider.create_mock.call_args.kwargs
    assert "system" not in payload


@pytest.mark.asyncio
async def test_chat_payload_includes_tools_when_present(
    provider: _TestAnthropic,
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="OK")],
        stop_reason="end_turn",
        usage=None,
        model_dump=dict,
    )
    provider.create_mock.return_value = fake_resp

    await provider.chat(
        [UserMessage(content="hi")],
        tools=[
            {"name": "tap", "description": "Tap", "input_schema": {"type": "object"}}
        ],
    )

    payload = provider.create_mock.call_args.kwargs
    assert payload["tools"] == [
        {
            "name": "tap",
            "description": "Tap",
            "input_schema": {"type": "object"},
        }
    ]


@pytest.mark.asyncio
async def test_chat_payload_omits_tools_when_empty(
    provider: _TestAnthropic,
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="OK")],
        stop_reason="end_turn",
        usage=None,
        model_dump=dict,
    )
    provider.create_mock.return_value = fake_resp

    await provider.chat([UserMessage(content="hi")], tools=[])

    payload = provider.create_mock.call_args.kwargs
    assert "tools" not in payload


# ---------- chat: error mapping ----------


def _conn_err() -> APIConnectionError:
    req = httpx.Request("POST", "https://x")
    return APIConnectionError(message="boom", request=req)


def _timeout_err() -> APITimeoutError:
    return APITimeoutError(httpx.Request("POST", "https://x"))


def _rate_limit_err() -> RateLimitError:
    req = httpx.Request("POST", "https://x")
    resp = httpx.Response(429, request=req, content=b'{"error":"limited"}')
    return RateLimitError(message="rate limited", response=resp, body={})


def _status_err(status: int, message: str = "boom") -> APIStatusError:
    req = httpx.Request("POST", "https://x")
    resp = httpx.Response(status, request=req, content=b"{}")
    return APIStatusError(message=message, response=resp, body=None)


@pytest.mark.asyncio
async def test_chat_maps_api_connection_error_to_transient(
    provider: _TestAnthropic,
) -> None:
    provider.create_mock.side_effect = _conn_err()

    with pytest.raises(ProviderTransientError, match=r"^transport: "):
        await provider.chat([UserMessage(content="x")], [])


@pytest.mark.asyncio
async def test_chat_maps_api_timeout_to_transient(provider: _TestAnthropic) -> None:
    provider.create_mock.side_effect = _timeout_err()

    with pytest.raises(ProviderTransientError, match=r"^transport: "):
        await provider.chat([UserMessage(content="x")], [])


@pytest.mark.asyncio
async def test_chat_maps_rate_limit_to_transient(provider: _TestAnthropic) -> None:
    provider.create_mock.side_effect = _rate_limit_err()

    with pytest.raises(ProviderTransientError, match=r"^rate limited: "):
        await provider.chat([UserMessage(content="x")], [])


@pytest.mark.asyncio
async def test_chat_maps_5xx_status_to_transient(
    provider: _TestAnthropic, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    provider.create_mock.side_effect = _status_err(503, "service unavailable")

    with caplog.at_level(
        logging.DEBUG, logger="physiclaw.provider.chat.anthropic_compat"
    ):
        with pytest.raises(ProviderTransientError, match=r"^HTTP 503: "):
            await provider.chat([UserMessage(content="x")], [])

    assert any("HTTP 503 (transient)" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_chat_maps_4xx_status_to_permanent(
    provider: _TestAnthropic, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    provider.create_mock.side_effect = _status_err(400, "bad model")

    with caplog.at_level(
        logging.DEBUG, logger="physiclaw.provider.chat.anthropic_compat"
    ):
        with pytest.raises(ProviderPermanentError, match=r"^HTTP 400: "):
            await provider.chat([UserMessage(content="x")], [])

    assert any("HTTP 400 (permanent)" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_chat_returns_assistant_message_on_success(
    provider: _TestAnthropic,
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hello", id=None)],
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=20,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        model_dump=lambda: {"raw": True},
    )
    provider.create_mock.return_value = fake_resp

    result = await provider.chat([UserMessage(content="hi")], tools=[])

    assert isinstance(result, AssistantMessage)
    assert result.content == "hello"
    assert result.finish_reason == FinishReason.STOP
    assert result.usage.completion_tokens == 20


def test_extract_system_text_concatenates_with_double_newline() -> None:
    out = _extract_system_text(
        [
            SystemMessage(content="a"),
            UserMessage(content="x"),
            SystemMessage(content="b"),
        ]
    )

    assert out == "a\n\nb"


def test_extract_system_text_returns_empty_when_no_systems() -> None:
    assert _extract_system_text([UserMessage(content="x")]) == ""


def test_extract_system_text_skips_empty_system_content() -> None:
    out = _extract_system_text(
        [SystemMessage(content=""), SystemMessage(content="real")]
    )

    assert out == "real"


def test_content_to_anthropic_string_passes_through() -> None:
    assert _content_to_anthropic("hello") == "hello"


def test_content_to_anthropic_text_block_emits_text_dict() -> None:
    assert _content_to_anthropic([TextBlock(text="x")]) == [
        {"type": "text", "text": "x"}
    ]


def test_content_to_anthropic_image_block_emits_base64_source() -> None:
    out = _content_to_anthropic([ImageBlock(media_type="image/jpeg", data_b64="aGk=")])

    assert out == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "aGk="},
        }
    ]


def test_content_to_anthropic_drops_unknown_block_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    class _Weird:
        pass

    # Block dispatch is shared — the warning is emitted by
    # `wire.encode_content`, tagged with the anthropic label.
    with caplog.at_level(logging.WARNING, logger="physiclaw.provider.chat.wire"):
        out = _content_to_anthropic([_Weird()])  # type: ignore[list-item]

    # Falls back to single empty-text block since list became empty.
    assert out == [{"type": "text", "text": ""}]
    assert any(
        r.getMessage().startswith("anthropic: dropping unknown block")
        and "_Weird" in r.getMessage()
        for r in caplog.records
    )


def test_content_to_anthropic_non_str_non_list_falls_back_to_str() -> None:
    assert _content_to_anthropic(42) == "42"  # type: ignore[arg-type]  # Exercise fallback for unexpected content.


def test_content_to_anthropic_none_falls_back_to_empty_string() -> None:
    assert _content_to_anthropic(None) == ""


def test_assistant_blocks_text_only() -> None:
    out = _assistant_blocks(
        AssistantMessage(content="hi", tool_calls=[], finish_reason=FinishReason.STOP)
    )

    assert out == [{"type": "text", "text": "hi"}]


def test_assistant_blocks_with_tool_calls() -> None:
    out = _assistant_blocks(
        AssistantMessage(
            content="reasoning",
            tool_calls=[ToolCall(id="t1", name="tap", arguments={"x": 1})],
            finish_reason=FinishReason.TOOL_CALLS,
        )
    )

    assert out == [
        {"type": "text", "text": "reasoning"},
        {"type": "tool_use", "id": "t1", "name": "tap", "input": {"x": 1}},
    ]


def test_assistant_blocks_empty_falls_back_to_empty_text(mocker) -> None:
    # Anthropic rejects empty assistant content arrays.
    out = _assistant_blocks(
        AssistantMessage(
            content="",
            tool_calls=[],
            finish_reason=FinishReason.STOP,
        )
    )

    assert out == [{"type": "text", "text": ""}]


def test_assistant_blocks_generates_id_when_tool_call_id_empty(mocker) -> None:
    mocker.patch(
        "physiclaw.provider.chat.anthropic_compat.uuid.uuid4",
        return_value=mocker.MagicMock(hex="abcdef1234567890"),
    )

    out = _assistant_blocks(
        AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="", name="t", arguments={})],
            finish_reason=FinishReason.TOOL_CALLS,
        )
    )

    assert out[0]["id"] == "auto_abcdef12"


def test_tool_to_anthropic_full_payload() -> None:
    out = _tool_to_anthropic(
        {
            "name": "tap",
            "description": "Tap a coord",
            "input_schema": {"type": "object", "properties": {}},
        }
    )

    assert out == {
        "name": "tap",
        "description": "Tap a coord",
        "input_schema": {"type": "object", "properties": {}},
    }


def test_tool_to_anthropic_missing_description_defaults_empty() -> None:
    out = _tool_to_anthropic({"name": "tap"})

    assert out["description"] == ""


@pytest.mark.parametrize("missing", [None, {}])
def test_tool_to_anthropic_missing_input_schema_defaults_to_empty_object(
    missing,
) -> None:
    tool = {"name": "x"}
    if missing is not None:
        tool["input_schema"] = missing

    out = _tool_to_anthropic(tool)

    assert out["input_schema"] == {"type": "object", "properties": {}}


# ---------- _from_anthropic_response ----------


def _response(
    content: list[SimpleNamespace], *, stop_reason: str | None = "end_turn"
) -> Mock:
    return Mock(
        spec=AnthropicMessage,
        content=content,
        stop_reason=stop_reason,
        usage=None,
        model_dump=dict,
    )


def test_from_response_extracts_text_blocks_joined_by_newline() -> None:
    resp = _response(
        [
            SimpleNamespace(type="text", text="hello"),
            SimpleNamespace(type="text", text="world"),
        ],
    )

    out = _from_anthropic_response(resp)

    assert out.content == "hello\nworld"
    assert out.tool_calls == []


def test_from_response_drops_thinking_blocks_from_content() -> None:
    # `thinking` blocks are stripped — only text + tool_use survive.
    resp = _response(
        [
            SimpleNamespace(type="thinking", thinking="internal"),
            SimpleNamespace(type="text", text="public"),
        ],
    )

    out = _from_anthropic_response(resp)

    assert out.content == "public"


def test_from_response_extracts_tool_use_blocks() -> None:
    resp = _response(
        [
            SimpleNamespace(type="tool_use", id="t1", name="tap", input={"x": 1}),
        ],
        stop_reason="tool_use",
    )

    out = _from_anthropic_response(resp)

    assert out.tool_calls == [ToolCall(id="t1", name="tap", arguments={"x": 1})]
    assert out.finish_reason == FinishReason.TOOL_CALLS


@pytest.mark.parametrize("stop_reason", ["future_unknown_reason", None])
def test_from_response_defaults_to_stop(stop_reason: str | None) -> None:
    resp = _response([SimpleNamespace(type="text", text="OK")], stop_reason=stop_reason)

    assert _from_anthropic_response(resp).finish_reason == FinishReason.STOP


def test_from_response_falls_back_to_dict_when_no_model_dump() -> None:
    # `dict(resp)` path — used when the SDK returns something that
    # isn't a Pydantic model (e.g. a stub in tests).
    class _DictableResp:
        def __init__(self) -> None:
            self.content = [SimpleNamespace(type="text", text="OK")]
            self.stop_reason = "end_turn"
            self.usage = None

        def keys(self) -> list[str]:
            return ["content", "stop_reason", "usage"]

        def __getitem__(self, key: str) -> object:
            if key == "content":
                return [{"type": "text", "text": "OK"}]
            return getattr(self, key)

    out = _from_anthropic_response(_DictableResp())  # type: ignore[arg-type]  # Exercise the legacy non-SDK fallback.

    assert isinstance(out.raw, dict)


@pytest.mark.parametrize(
    "bad_block",
    [
        None,
        {},
        {"type": "text", "text": ["invalid"]},
        {"type": "tool_use", "id": None, "name": "peek", "input": {}},
        {"type": "tool_use", "id": "", "name": "peek", "input": {}},
        {"type": "tool_use", "id": "t2", "name": "", "input": {}},
        {"type": "tool_use", "id": "t2", "name": "peek", "input": []},
    ],
)
@pytest.mark.filterwarnings("error:Pydantic serializer warnings:UserWarning")
async def test_chat_rejects_entire_malformed_signed_tool_response(
    bad_block, respx_mock
):
    content = [
        {"type": "thinking", "thinking": "private", "signature": "signed"},
        bad_block,
        {"type": "tool_use", "id": "t1", "name": "peek", "input": {}},
    ]
    respx_mock.post("https://api.anthropic.test/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "reply",
                "type": "message",
                "role": "assistant",
                "model": "test",
                "content": content,
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
        )
    )
    provider = _TestAnthropic(model="test", base_url="https://api.anthropic.test")

    try:
        with pytest.raises(ProviderTransientError, match="invalid response"):
            await provider.chat([UserMessage(content="look")], [], thinking="low")
    finally:
        await provider.aclose()


@pytest.mark.parametrize("content", ["invalid", {"type": "text", "text": "invalid"}])
@pytest.mark.filterwarnings("error:Pydantic serializer warnings:UserWarning")
async def test_chat_rejects_non_list_content(content, respx_mock):
    respx_mock.post("https://api.anthropic.test/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "reply",
                "type": "message",
                "role": "assistant",
                "model": "test",
                "content": content,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
        )
    )
    provider = _TestAnthropic(model="test", base_url="https://api.anthropic.test")

    try:
        with pytest.raises(
            ProviderTransientError, match="content must be a list"
        ) as caught:
            await provider.chat([UserMessage(content="hi")], [])
        assert isinstance(caught.value.reply, AssistantMessage)
        assert caught.value.reply.raw["content"] == content
    finally:
        await provider.aclose()


# ---------- _parse_anthropic_usage ----------


def test_parse_usage_returns_zero_filled_when_resp_has_no_usage() -> None:
    resp = SimpleNamespace(usage=None)

    assert _parse_anthropic_usage(resp) == Usage()


def test_parse_usage_sums_fresh_cached_created_into_prompt_tokens() -> None:
    resp = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=20,
            cache_read_input_tokens=100,
            cache_creation_input_tokens=5,
        )
    )

    out = _parse_anthropic_usage(resp)

    # prompt_tokens = fresh + cached + created = 10 + 100 + 5
    assert out.prompt_tokens == 115
    assert out.completion_tokens == 20
    assert out.cached_tokens == 100
    assert out.cache_creation_tokens == 5


def test_parse_usage_handles_missing_attrs_as_zero() -> None:
    out = _parse_anthropic_usage(SimpleNamespace(usage=SimpleNamespace()))

    assert out == Usage()


def test_parse_usage_handles_none_attribute_values_as_zero() -> None:
    out = _parse_anthropic_usage(
        SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=None,
                output_tokens=None,
                cache_read_input_tokens=None,
                cache_creation_input_tokens=None,
            )
        )
    )

    assert out == Usage()


# ---------- thinking: a budget, and room beyond it ----------


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        [{"type": "thinking", "thinking": "private", "signature": "signed"}],
        [{"type": "redacted_thinking", "data": "encrypted"}],
        [
            {"type": "thinking", "thinking": "", "signature": "signed"},
            {"type": "redacted_thinking", "data": "encrypted"},
        ],
    ],
)
async def test_chat_preserves_signed_thinking_on_tool_continuation(
    provider: _TestAnthropic, thinking_blocks: list[dict[str, str]]
) -> None:
    reply = AnthropicMessage.model_validate(
        {
            "id": "response-1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [
                *thinking_blocks,
                {"type": "text", "text": "Checking"},
                {"type": "tool_use", "id": "t1", "name": "peek", "input": {}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 2},
        }
    )
    provider.create_mock.return_value = reply
    history = [UserMessage(content="look")]

    assistant = await provider.chat(history, [], thinking="low")
    await provider.chat(
        [*history, assistant, ToolResultMessage(tool_call_id="t1", content="screen")],
        [],
        thinking="low",
    )

    payload = provider.create_mock.call_args.kwargs
    assert payload["messages"][1]["content"] == reply.model_dump()["content"]
    assert assistant.content == "Checking"
    assert assistant.tool_calls == [ToolCall(id="t1", name="peek", arguments={})]


@pytest.mark.asyncio
async def test_a_think_level_becomes_a_budget_with_room_for_the_answer(
    provider: _TestAnthropic, mocker
) -> None:
    fake_resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hi", id=None)],
        stop_reason="end_turn",
        usage=None,
        model_dump=lambda: {"id": "m1"},
    )
    provider.create_mock.return_value = fake_resp

    await provider.chat([UserMessage(content="ping")], tools=[], thinking="medium")
    medium = provider.create_mock.call_args.kwargs
    await provider.chat([UserMessage(content="ping")], tools=[], thinking="off")
    off = provider.create_mock.call_args.kwargs

    assert medium["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert medium["max_tokens"] == _DEFAULT_MAX_TOKENS + 4096
    assert "thinking" not in off and off["max_tokens"] == _DEFAULT_MAX_TOKENS


@pytest.mark.parametrize("container", [list, tuple])
def test_signed_history_serialization_does_not_mutate_retained_response(container):
    content = [
        {"type": "thinking", "thinking": "private", "signature": "signed"},
        {"type": "tool_use", "id": "t1", "name": "peek", "input": {}},
    ]
    assistant = AssistantMessage(
        content="",
        tool_calls=[ToolCall(id="t1", name="peek", arguments={})],
        finish_reason=FinishReason.TOOL_CALLS,
        vendor_extra={"anthropic": {"content": container(content)}},
    )
    provider = _TestAnthropic(model="test")

    wire = provider.serialize_history([assistant])
    assert isinstance(wire[0]["content"], list)
    assert wire[0]["content"][0]["signature"] == "signed"
    wire[0]["content"][0]["signature"] = "changed outbound copy"

    assert isinstance(assistant.vendor_extra["anthropic"]["content"], (tuple, list))
    assert assistant.vendor_extra["anthropic"]["content"][0]["signature"] == "signed"


async def test_generate_structured_signed_continuation_keeps_original_envelope(
    provider,
):
    from physiclaw.contract.structured import OutputSpec

    response = AnthropicMessage.model_validate(
        {
            "id": "r",
            "model": "claude-test",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "opaque", "signature": "signed"},
                {
                    "type": "tool_use",
                    "id": "envelope",
                    "name": "submit_turn",
                    "input": {"ok": True},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }
    )
    provider.create_mock.return_value = response
    spec = OutputSpec("sample", {"type": "object"}, decode_object)
    captured: list[dict[str, object]] = []

    result = await provider.generate_structured(
        [], spec, thinking="high", on_request=captured.append
    )
    following = provider.build_request(
        [result.reply, ToolResultMessage("envelope", "action failed", is_error=True)],
        [],
        output_spec=spec,
        thinking="high",
    )

    assert following["messages"][0]["content"] == response.model_dump()["content"]
    assert following["messages"][1]["content"][0]["tool_use_id"] == "envelope"
    assert following["messages"][1]["content"][0]["is_error"] is True
    assert captured[0]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }
    assert isinstance(captured[0]["tools"], list)
    assert captured[0]["tools"][0]["name"] == "submit_turn"
