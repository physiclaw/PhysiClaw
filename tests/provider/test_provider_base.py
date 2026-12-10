"""Tests for chat contracts, shared orchestration and inherited client behavior.

Chat contracts live in `physiclaw.contract.chat`. BaseChatProvider owns
attempts and usage accounting, and inherits client setup from BaseAPIProvider.
Tests use a small `_TestProvider(BaseChatProvider)` stub to exercise those
shared behaviors without a vendor transport.

Accepted equivalent mutmut survivors:

  - Local-variable type annotations `Type | None` ↔ `Type & None` —
    not evaluated at runtime.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from httpx import AsyncClient

from physiclaw.common.provider_errors import (
    ProviderConfigurationError,
    ProviderError,
    ProviderPermanentError,
    ProviderRequestError,
    ProviderTransientError,
)
from physiclaw.contract.chat import ChatProvider
from physiclaw.contract.dto import (
    AssistantMessage,
    FinishReason,
    ImageBlock,
    Message,
    SystemMessage,
    TextBlock,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from physiclaw.contract.structured import OutputSpec
from physiclaw.provider.chat.base import BaseChatProvider
from physiclaw.provider.chat.history import (
    EPHEMERAL_CACHE_CONTROL,
    NO_CACHE_MARKERS,
    CacheMarkers,
    EncodedMessage,
    serialize_history,
)
from tests.support.provider_responses import decode_object
from tests.timing_helpers import wait_for

# ---------- a minimal concrete stub for inherited-behavior tests ----------


class _TestProvider(BaseChatProvider):
    PROVIDER_ID = "stub"
    BASE_URL = "https://stub.example/v1"

    def _encode_message(self, msg: Message) -> EncodedMessage:
        if isinstance(msg, SystemMessage):
            return {"role": "system", "content": msg.content}
        if isinstance(msg, UserMessage):
            return {"role": "user", "content": msg.content}
        if isinstance(msg, ToolResultMessage):
            return {"role": "tool", "id": msg.tool_call_id, "content": msg.content}
        if isinstance(msg, AssistantMessage):
            return {"role": "assistant", "content": msg.content}
        return None


@pytest.fixture(autouse=True)
def _stub_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUB_API_KEY", "test-key")


@pytest.fixture
def stub() -> _TestProvider:
    return _TestProvider()


class _RecordingMarkers(CacheMarkers):
    """Marker factory that records what it was asked to mark and tags
    the returned copies, so tests can pin *where* the template applies
    markers without a concrete wire shape."""

    def __init__(self) -> None:
        self.system_entries: list[dict[str, object]] = []
        self.stub_entries: list[dict[str, object]] = []
        self.tail_entries: list[dict[str, object]] = []

    def mark_system(self, entry: dict[str, object]) -> dict[str, object]:
        self.system_entries.append(entry)
        return {**entry, "marked": "system"}

    def mark_stub(self, entry: dict[str, object]) -> dict[str, object]:
        self.stub_entries.append(entry)
        return {**entry, "marked": "stub"}

    def mark_tail(self, entry: dict[str, object]) -> dict[str, object]:
        self.tail_entries.append(entry)
        return {**entry, "marked": "tail"}


# ---------- error hierarchy ----------


def test_provider_error_is_exception_subclass() -> None:
    assert issubclass(ProviderError, Exception)


def test_provider_transient_error_is_provider_error_subclass() -> None:
    assert issubclass(ProviderTransientError, ProviderError)


def test_provider_permanent_error_is_provider_error_subclass() -> None:
    assert issubclass(ProviderPermanentError, ProviderError)


def test_transient_and_permanent_are_distinct() -> None:
    assert not issubclass(ProviderTransientError, ProviderPermanentError)
    assert not issubclass(ProviderPermanentError, ProviderTransientError)


def test_request_error_does_not_imply_provider_failure() -> None:
    assert issubclass(ProviderRequestError, ProviderError)
    assert not issubclass(ProviderRequestError, ProviderPermanentError)
    assert not issubclass(ProviderRequestError, ProviderTransientError)


# ---------- Protocol & constants ----------


def test_provider_protocol_is_importable() -> None:
    assert hasattr(ChatProvider, "chat")
    assert hasattr(ChatProvider, "generate_structured")
    assert hasattr(ChatProvider, "aclose")
    assert not hasattr(ChatProvider, "build_request")
    assert not hasattr(ChatProvider, "serialize_history")


def test_ephemeral_cache_control_constant_pinned() -> None:
    assert EPHEMERAL_CACHE_CONTROL == {"type": "ephemeral"}


# ---------- BaseChatProvider class attributes ----------


def test_baseprovider_default_class_attributes_pinned() -> None:
    assert BaseChatProvider.PROVIDER_ID == ""
    assert BaseChatProvider.BASE_URL == ""
    assert BaseChatProvider.API_KEY_ENV_VARS == ()


def test_init_raises_when_provider_id_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NoId(BaseChatProvider):
        PROVIDER_ID = ""
        BASE_URL = "https://x"

    with pytest.raises(
        RuntimeError,
        match=r"^_NoId: PROVIDER_ID and BASE_URL must be set on the subclass$",
    ):
        _NoId()


def test_init_raises_when_base_url_missing() -> None:
    class _NoUrl(BaseChatProvider):
        PROVIDER_ID = "noid"
        BASE_URL = ""

    with pytest.raises(
        RuntimeError,
        match=r"^_NoUrl: PROVIDER_ID and BASE_URL must be set on the subclass$",
    ):
        _NoUrl()


def test_init_raises_with_missing_key_message_when_no_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STUB_API_KEY", raising=False)
    from physiclaw.common import config

    monkeypatch.setattr(config, "CONFIG", config.Config())

    with pytest.raises(
        ProviderConfigurationError,
        match=(
            r"^stub credential not found\. Set STUB_API_KEY env var "
            r"or \[provider\] stub_api_key in ~/\.physiclaw/config\.toml\.$"
        ),
    ):
        _TestProvider()


def test_init_default_timeout_is_120_seconds() -> None:
    import inspect

    sig = inspect.signature(BaseChatProvider.__init__)
    assert sig.parameters["timeout"].default == 120.0


def test_init_uses_explicit_model_arg(stub: _TestProvider) -> None:
    p = _TestProvider(model="my-model")

    assert p.model == "my-model"


def test_init_falls_back_to_model_env_var_when_arg_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUB_MODEL", "from-env")

    p = _TestProvider()

    assert p.model == "from-env"


def test_init_model_falls_back_to_empty_string_when_arg_and_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STUB_MODEL", raising=False)

    p = _TestProvider()

    assert p.model == ""


# ---------- _build_client / _auth_headers ----------


def test_build_client_uses_resolved_base_url_when_arg_omitted() -> None:
    p = _TestProvider()

    assert isinstance(p._client, AsyncClient)
    assert str(p._client.base_url).rstrip("/") == "https://stub.example/v1"


def test_build_client_uses_explicit_base_url_arg() -> None:
    p = _TestProvider(base_url="https://override.example/v2")

    assert isinstance(p._client, AsyncClient)
    assert str(p._client.base_url).rstrip("/") == "https://override.example/v2"


def test_build_client_includes_authorization_header() -> None:
    p = _TestProvider()

    assert isinstance(p._client, AsyncClient)
    assert p._client.headers["Authorization"] == "Bearer test-key"
    assert p._client.headers["Content-Type"] == "application/json"


def test_build_client_returns_httpx_async_client() -> None:
    p = _TestProvider()

    assert isinstance(p._client, httpx.AsyncClient)


def test_build_client_honours_system_proxy() -> None:
    # The provider is an external endpoint, so its client must trust the proxy
    # env (HTTP(S)_PROXY) — the inverse of the localhost clients that bypass it.
    # Guards against a future "unify proxy handling" change breaking LLM access.
    p = _TestProvider()

    assert isinstance(p._client, AsyncClient)
    assert p._client.trust_env is True


def test_resolved_base_url_returns_class_default_when_no_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from physiclaw.common import model_ref

    monkeypatch.setattr(model_ref, "provider_base_url_override", lambda pid: None)

    assert _TestProvider._resolved_base_url() == "https://stub.example/v1"


def test_resolved_base_url_uses_config_override_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from physiclaw.common import model_ref

    monkeypatch.setattr(
        model_ref, "provider_base_url_override", lambda pid: "https://proxy/v3"
    )

    assert _TestProvider._resolved_base_url() == "https://proxy/v3"


def test_auth_headers_default_uses_bearer_scheme() -> None:
    p = _TestProvider()

    assert p._auth_headers("xyz") == {"Authorization": "Bearer xyz"}


# ---------- credential declarations ----------


def test_env_vars_default_is_uppercase_id_underscore_API_KEY() -> None:
    assert _TestProvider.credentials().env_vars == ("STUB_API_KEY",)


def test_env_vars_uses_explicit_API_KEY_ENV_VARS_when_set() -> None:
    class _Multi(BaseChatProvider):
        PROVIDER_ID = "multi"
        BASE_URL = "https://x"
        API_KEY_ENV_VARS = ("MULTI_KEY", "ALT_MULTI_KEY")

    assert _Multi.credentials().env_vars == ("MULTI_KEY", "ALT_MULTI_KEY")


def test_config_key_is_lowercase_id_underscore_api_key() -> None:
    assert _TestProvider.credentials().config_key == "stub_api_key"


# ---------- CredentialSpec.missing_message ----------


def test_missing_key_message_lists_each_env_var_with_slashes() -> None:
    class _Multi(BaseChatProvider):
        PROVIDER_ID = "multi"
        BASE_URL = "https://x"
        API_KEY_ENV_VARS = ("MULTI_KEY", "ALT_MULTI_KEY")

    assert _Multi.credentials().missing_message("multi") == (
        "multi credential not found. Set MULTI_KEY / ALT_MULTI_KEY env var "
        "or [provider] multi_api_key in ~/.physiclaw/config.toml."
    )


def test_serialize_history_dispatches_each_message_through_encode(
    stub: _TestProvider,
) -> None:
    history: list[Message] = [
        SystemMessage(content="sys"),
        UserMessage(content="hi"),
        AssistantMessage(content="ack", tool_calls=[], finish_reason=FinishReason.STOP),
    ]

    out = stub.serialize_history(history)

    assert [e["role"] for e in out] == ["system", "user", "assistant"]


def test_serialize_history_marks_system_at_index_zero(
    stub: _TestProvider,
) -> None:
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers

    out = stub.serialize_history([SystemMessage(content="sys")])

    assert markers.system_entries == [{"role": "system", "content": "sys"}]
    assert out[0]["marked"] == "system"


def test_system_marker_preserves_encoder_entries() -> None:
    entries: list[dict[str, object]] = [{"role": "system"}, {"role": "user"}]
    out = serialize_history(
        [SystemMessage(content="sys")],
        encode_message=lambda _: entries,
        markers=_RecordingMarkers(),
    )

    assert out == [{"role": "system", "marked": "system"}, {"role": "user"}]
    assert entries == [{"role": "system"}, {"role": "user"}]


def test_serialize_history_does_not_mark_system_at_non_zero_index(
    stub: _TestProvider,
) -> None:
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers

    stub.serialize_history([UserMessage(content="hi"), SystemMessage(content="late")])

    assert markers.system_entries == []


def test_serialize_history_marks_last_superseded_tool_result_stub(
    stub: _TestProvider,
) -> None:
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers
    earlier_stub = ToolResultMessage(
        tool_call_id="t1", content="old", is_superseded=True
    )
    later_stub = ToolResultMessage(
        tool_call_id="t2", content="newer", is_superseded=True
    )

    out = stub.serialize_history([earlier_stub, UserMessage(content="x"), later_stub])

    assert [e["id"] for e in markers.stub_entries] == ["t2"]
    assert out[2]["marked"] == "stub"


def test_zero_stub_count_keeps_only_the_tail_marker(stub: _TestProvider) -> None:
    markers = _RecordingMarkers()
    markers.stub_count = 0
    stub.CACHE_MARKERS = markers

    out = stub.serialize_history(
        [ToolResultMessage(tool_call_id="t1", content="old", is_superseded=True)]
    )

    assert markers.stub_entries == []
    assert out[0]["marked"] == "tail"


def test_serialize_history_marks_last_tool_result_as_tail(
    stub: _TestProvider,
) -> None:
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers
    history: list[Message] = [
        ToolResultMessage(tool_call_id="t1", content="a"),
        ToolResultMessage(tool_call_id="t2", content="b"),
        UserMessage(content="volatile tail"),  # rides after; never marked
    ]

    out = stub.serialize_history(history)

    assert [e["id"] for e in markers.tail_entries] == ["t2"]
    assert out[1]["marked"] == "tail"
    assert "marked" not in out[2]


def test_serialize_history_marks_stub_and_tail_on_distinct_results(
    stub: _TestProvider,
) -> None:
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers
    history: list[Message] = [
        ToolResultMessage(tool_call_id="t1", content="old", is_superseded=True),
        ToolResultMessage(tool_call_id="t2", content="live"),
    ]

    out = stub.serialize_history(history)

    assert out[0]["marked"] == "stub"
    assert out[1]["marked"] == "tail"


def test_serialize_history_dual_tail_anchors_straddle_the_live_screen(
    stub: _TestProvider,
) -> None:
    # Two moving anchors: the result BEFORE the live screen (survives
    # the next supersede rewrite) and the last result overall (advances
    # every turn) — here that last result IS the live screen ([note,
    # view] dispatch order).
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers
    history: list[Message] = [
        ToolResultMessage(tool_call_id="note_1", content="noted"),
        ToolResultMessage(
            tool_call_id="peek_1",
            content=[
                TextBlock(text="listing"),
                ImageBlock(media_type="image/jpeg", data_b64="QUJD"),
            ],
        ),
    ]

    out = stub.serialize_history(history)

    assert [e["id"] for e in markers.tail_entries] == ["note_1", "peek_1"]
    assert out[0]["marked"] == "tail"
    assert out[1]["marked"] == "tail"


def test_serialize_history_single_tail_when_nothing_precedes_the_live_screen(
    stub: _TestProvider,
) -> None:
    # [view, note] dispatch order with no earlier results: no pre-view
    # anchor exists; only the advancing last-result anchor is marked.
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers
    history: list[Message] = [
        ToolResultMessage(
            tool_call_id="peek_1",
            content=[
                TextBlock(text="listing"),
                ImageBlock(media_type="image/jpeg", data_b64="QUJD"),
            ],
        ),
        ToolResultMessage(tool_call_id="note_1", content="noted"),
    ]

    out = stub.serialize_history(history)

    assert [e["id"] for e in markers.tail_entries] == ["note_1"]
    assert "marked" not in out[0]
    assert out[1]["marked"] == "tail"


def test_serialize_history_skips_tail_when_it_is_the_marked_stub(
    stub: _TestProvider,
) -> None:
    # The newest tool result IS the latest superseded stub — one anchor,
    # not two stacked marks on the same entry.
    markers = _RecordingMarkers()
    stub.CACHE_MARKERS = markers
    history: list[Message] = [
        ToolResultMessage(tool_call_id="t1", content="stale", is_superseded=True),
    ]

    out = stub.serialize_history(history)

    assert out[0]["marked"] == "stub"
    assert markers.tail_entries == []


def test_serialize_history_skips_messages_when_encode_returns_none() -> None:
    class _NoneEncoder(_TestProvider):
        def _encode_message(self, msg: Message) -> EncodedMessage:
            return None

    out = _NoneEncoder().serialize_history(
        [SystemMessage(content="x"), UserMessage(content="y")]
    )

    assert out == []


def test_serialize_history_continues_past_none_encoded_message() -> None:
    # `continue` on `entries is None` must NOT be `break` — a mid-list
    # None must skip just that message, not abort the loop.
    class _MixedEncoder(_TestProvider):
        def _encode_message(self, msg: Message) -> EncodedMessage:
            if isinstance(msg, SystemMessage):
                return None  # skip systems
            return {"role": "user", "content": getattr(msg, "content", "")}

    out = _MixedEncoder().serialize_history(
        [SystemMessage(content="skip-me"), UserMessage(content="kept")]
    )

    assert out == [{"role": "user", "content": "kept"}]


def test_serialize_history_continues_past_empty_list_encoded_message() -> None:
    # `continue` on the post-list-coerce empty check must NOT be `break`.
    class _EmptyMidEncoder(_TestProvider):
        def _encode_message(self, msg: Message) -> EncodedMessage:
            if isinstance(msg, SystemMessage):
                return []  # empty list → also skip
            return {"role": "user", "content": getattr(msg, "content", "")}

    out = _EmptyMidEncoder().serialize_history(
        [SystemMessage(content="skip-me"), UserMessage(content="kept")]
    )

    assert out == [{"role": "user", "content": "kept"}]


def test_serialize_history_handles_list_form_from_encode() -> None:
    class _ListEncoder(_TestProvider):
        def _encode_message(self, msg: Message) -> EncodedMessage:
            return [{"role": "tool", "part": 1}, {"role": "user", "part": 2}]

    out = _ListEncoder().serialize_history([UserMessage(content="x")])

    assert out == [{"role": "tool", "part": 1}, {"role": "user", "part": 2}]


@pytest.mark.parametrize("with_tail", [False, True])
def test_split_images_follow_all_parallel_tool_receipts(with_tail, monkeypatch):
    from physiclaw.provider.vendors.google.chat import GoogleChatProvider

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    provider = GoogleChatProvider()
    history: list[Message] = [
        AssistantMessage(
            content="",
            tool_calls=[ToolCall("one", "peek", {}), ToolCall("two", "note", {})],
            finish_reason=FinishReason.TOOL_CALLS,
        ),
        ToolResultMessage(
            "one", [ImageBlock(media_type="image/jpeg", data_b64="QUJD")]
        ),
        ToolResultMessage("two", "noted"),
    ]
    if with_tail:
        history.append(UserMessage("next turn"))

    wire = provider.serialize_history(history)

    assert [message["role"] for message in wire[:4]] == [
        "assistant",
        "tool",
        "tool",
        "user",
    ]
    assert [message["tool_call_id"] for message in wire[1:3]] == ["one", "two"]
    assert isinstance(wire[3]["content"], list)
    assert wire[3]["content"][0]["type"] == "image_url"
    assert len(wire) == 4 + with_tail
    if with_tail:
        assert wire[-1]["content"] == "next turn"


def test_serialize_history_skips_empty_list_from_encode() -> None:
    class _EmptyEncoder(_TestProvider):
        def _encode_message(self, msg: Message) -> EncodedMessage:
            return []

    out = _EmptyEncoder().serialize_history([UserMessage(content="x")])

    assert out == []


# ---------- raises on the not-yet-overridden hooks ----------


def test_default_encode_message_raises_not_implemented_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Construct a NEW BaseChatProvider subclass that doesn't override encode.
    monkeypatch.setenv("BARE_API_KEY", "k")

    class _Bare(BaseChatProvider):
        PROVIDER_ID = "bare"
        BASE_URL = "https://x"

    p = _Bare()

    with pytest.raises(
        NotImplementedError,
        match=r"^_Bare must implement _encode_message$",
    ):
        p._encode_message(SystemMessage(content="x"))


@pytest.mark.asyncio
async def test_default_chat_raises_not_implemented_error(
    stub: _TestProvider,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match=r"^_TestProvider must implement _chat$",
    ):
        await stub.chat([], [])


@pytest.mark.asyncio
async def test_default_list_models_raises_not_implemented_error(
    stub: _TestProvider,
) -> None:
    with pytest.raises(
        NotImplementedError,
        match=r"^_TestProvider must implement list_models$",
    ):
        await stub.list_models()


# ---------- CacheMarkers null object ----------


def test_base_provider_cache_markers_defaults_to_null_object() -> None:
    assert BaseChatProvider.CACHE_MARKERS is NO_CACHE_MARKERS


def test_no_cache_markers_mark_system_is_identity() -> None:
    entry: dict[str, object] = {"role": "system", "content": "x"}

    assert NO_CACHE_MARKERS.mark_system(entry) is entry


def test_no_cache_markers_mark_tail_is_identity() -> None:
    entry: dict[str, object] = {"role": "tool", "content": "x"}

    assert NO_CACHE_MARKERS.mark_tail(entry) is entry


def test_no_cache_markers_mark_stub_is_identity() -> None:
    entry: dict[str, object] = {"role": "tool", "content": "x"}

    assert NO_CACHE_MARKERS.mark_stub(entry) is entry


def test_serialize_history_leaves_entries_unmarked_with_null_markers(
    stub: _TestProvider,
) -> None:
    # `_TestProvider` inherits NO_CACHE_MARKERS — both anchor
    # positions must come through untouched.
    out = stub.serialize_history(
        [
            SystemMessage(content="sys"),
            ToolResultMessage(tool_call_id="t1", content="old", is_superseded=True),
        ]
    )

    assert out == [
        {"role": "system", "content": "sys"},
        {"role": "tool", "id": "t1", "content": "old"},
    ]


# ---------- aclose ----------


@pytest.mark.asyncio
async def test_aclose_closes_underlying_client(stub: _TestProvider, mocker) -> None:
    aclose_mock = mocker.patch.object(stub._client, "aclose")

    await stub.aclose()

    aclose_mock.assert_awaited_once()


# ---------- the usage door ----------


class _Sink:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    def write(self, event: dict[str, object]) -> bool:
        self.events.append(event)
        return True


class _UsageProvider(_TestProvider):
    """A wire-shape stand-in: `_chat` answers with a fixed usage block."""

    def __init__(self, usage: Usage | Exception) -> None:
        super().__init__(model="m1")
        self._usage = usage

    async def _chat(self, history, tools, **kw):
        if isinstance(self._usage, Exception):
            raise self._usage
        return AssistantMessage(
            content="ok",
            tool_calls=[],
            finish_reason=FinishReason.STOP,
            usage=self._usage,
            response_id="resp_1",
            response_model="m1-20260101",
        )


class _BrokenSink:
    def write(self, event: dict[str, object]) -> bool:
        raise OSError("trace disk full")


async def test_chat_failed_usage_sink_preserves_successful_response() -> None:
    provider = _UsageProvider(Usage(prompt_tokens=7))
    provider.usage_sink = _BrokenSink()

    result = await provider.chat([], [])

    assert result.content == "ok"
    assert result.usage.prompt_tokens == 7


async def test_chat_failed_usage_sink_preserves_original_provider_error() -> None:
    failure = ProviderTransientError("upstream unavailable")
    provider = _UsageProvider(failure)
    provider.usage_sink = _BrokenSink()

    with pytest.raises(ProviderTransientError) as caught:
        await provider.chat([], [])

    assert caught.value is failure


async def test_chat_writes_one_usage_event_per_call_with_model_time_and_buckets(
    monkeypatch,
) -> None:
    monkeypatch.setenv("STUB_API_KEY", "k")
    provider = _UsageProvider(
        Usage(
            prompt_tokens=1000,
            completion_tokens=50,
            cached_tokens=800,
            cache_creation_tokens=100,
        )
    )
    sink = _Sink()
    provider.usage_sink = sink

    await provider.chat([], [], purpose="micro")
    await provider.chat([], [])

    assert [e["event"] for e in sink.events] == ["usage", "usage"]
    first, second = sink.events
    assert first["call"] == "micro" and second["call"] == "turn"
    assert first["model"] == "stub/m1" and first["turn"] is None  # the trace stamps it
    assert first["response_model"] == "m1-20260101" and first["response_id"] == "resp_1"
    assert isinstance(first["elapsed_ms"], int) and first["error"] is None
    assert (
        first["input"],
        first["input_new"],
        first["cache_read"],
        first["cache_write"],
        first["output"],
    ) == (
        1000,
        100,
        800,
        100,
        50,
    )


async def test_chat_without_a_sink_writes_nothing(monkeypatch) -> None:
    monkeypatch.setenv("STUB_API_KEY", "k")
    silent = _UsageProvider(Usage(prompt_tokens=10))

    await silent.chat([], [])  # no sink attached: a one-off probe — nothing to write to


async def test_unreported_usage_still_records_the_call(monkeypatch) -> None:
    # A provider that returns no usage block leaves zeros — "not
    # reported" — but the call, its model and its time stay on record.
    monkeypatch.setenv("STUB_API_KEY", "k")
    unreported = _UsageProvider(Usage())
    sink = _Sink()
    unreported.usage_sink = sink

    await unreported.chat([], [])

    (event,) = sink.events
    assert event["model"] == "stub/m1" and event["input"] == 0 and event["output"] == 0


async def test_a_failed_call_is_recorded_with_its_error_class(monkeypatch) -> None:
    # Every call is on record, answered or not: the failure's model, time
    # and error class, with zero tokens — then the exception continues.
    monkeypatch.setenv("STUB_API_KEY", "k")
    provider = _UsageProvider(TimeoutError("slow"))
    sink = _Sink()
    provider.usage_sink = sink

    with pytest.raises(TimeoutError):
        await provider.chat([], [])

    (event,) = sink.events
    assert event["error"] == "TimeoutError" and event["model"] == "stub/m1"
    assert event["input"] == 0 and event["output"] == 0


@pytest.mark.parametrize("structured", [False, True])
async def test_cancelled_request_is_accounted_without_suppressing_cancellation(
    stub, mocker, structured
) -> None:
    entered = asyncio.Event()

    async def pending(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    mocker.patch.object(stub, "_chat", side_effect=pending)
    sink = _Sink()
    stub.usage_sink = sink
    task = asyncio.create_task(
        stub.generate_structured([], OutputSpec("sample", {}, decode_object))
        if structured
        else stub.chat([], [])
    )
    await wait_for(entered.wait())
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await wait_for(task)
    finally:
        await stub.aclose()

    (event,) = sink.events
    assert event["error"] == "CancelledError"
    assert event["input"] == event["output"] == 0
    assert event["response_id"] == ""
