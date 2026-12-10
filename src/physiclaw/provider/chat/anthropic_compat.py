"""Translate chat requests and replies for Anthropic's Messages API.

Cache markers can cover the system prompt, a superseded screen, and recent results
on either side of the latest screen. The earlier result can remain reusable when
the next screen replaces the current one.

Signed and redacted thinking blocks retain their original order in provider
metadata for tool continuations. They stay out of public assistant text.
"""

import logging
import uuid
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, cast

from physiclaw.common.provider_errors import (
    ProviderConfigurationError,
    ProviderPermanentError,
    ProviderTransientError,
)
from physiclaw.contract.chat import RequestObserver, ToolSchemas
from physiclaw.contract.dto import (
    AssistantMessage,
    ContentBlock,
    FinishReason,
    Message,
    OutputResultMessage,
    SystemMessage,
    Thinking,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from physiclaw.contract.structured import OutputSpec
from physiclaw.contract.turn import TurnMetadata
from physiclaw.provider.chat.base import THINKING_BUDGETS, BaseChatProvider
from physiclaw.provider.chat.history import EPHEMERAL_CACHE_CONTROL, CacheMarkers
from physiclaw.provider.chat.usage import token_count
from physiclaw.provider.chat.wire import (
    anthropic_image_part,
    encode_content,
    output_result_to_message,
)
from physiclaw.provider.client.configuration import configured_base_url
from physiclaw.provider.client.http_errors import describe, retry_after_seconds

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from anthropic.types import Message as AnthropicMessage
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

# `anthropic` SDK is lazy-imported inside `_build_client` and `_chat` so
# `physiclaw --help` (and any session that doesn't pick this provider)
# avoids loading the ~3MB SDK + transitive deps.

log = logging.getLogger(__name__)

# Anthropic requires `max_tokens` on every request. 8192 is comfortable
# for tool-loop turns; bump if responses get truncated.
_DEFAULT_MAX_TOKENS = 8192

# Anthropic rejects empty content arrays; this is the canonical
# fallback for both the content encoder and assistant blocks.
# Treat as immutable — never mutate.
_EMPTY_TEXT_BLOCK: dict[str, object] = {"type": "text", "text": ""}
_EMPTY_CONTENT = [_EMPTY_TEXT_BLOCK]

_STOP_REASON_MAP: dict[str, FinishReason] = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "tool_use": FinishReason.TOOL_CALLS,
    # `refusal`, `pause_turn`, etc. fall through to STOP.
}


class AnthropicCacheMarkers(CacheMarkers):
    """Mark the final block of each receipt, including multipart feedback.

    System content is marked separately in build_request().
    """

    def mark_stub(self, entry: dict[str, object]) -> dict[str, object]:
        return _mark_tool_result(entry)

    def mark_tail(self, entry: dict[str, object]) -> dict[str, object]:
        return _mark_tool_result(entry)


class AnthropicCompatibleProvider(BaseChatProvider):
    """Anthropic Messages protocol over AsyncAnthropic.

    This adapter owns SDK requests, native encoding, decoding and cache
    markers. BaseAPIProvider supplies credentials and client lifetime;
    BaseChatProvider owns generation entry points and usage accounting.
    """

    _client: "AsyncAnthropic"
    CACHE_MARKERS: CacheMarkers = AnthropicCacheMarkers()

    def _build_client(
        self, key: str, *, timeout: float, base_url: str | None
    ) -> "AsyncAnthropic":
        """Override: use Anthropic's official async SDK instead of httpx
        directly. Lazy-imported so non-anthropic sessions don't pay the
        SDK load cost.

        The SDK's internal httpx client defaults to ``trust_env=True``, so it
        honours ``HTTP(S)_PROXY`` for this external endpoint — consistent with
        the base ``_build_client`` and the deliberate inverse of the localhost
        clients that bypass the proxy. Don't pass a bespoke ``http_client`` just
        to set that: it would drop the SDK's tuned connection defaults."""
        from anthropic import AsyncAnthropic

        return AsyncAnthropic(
            api_key=key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    @classmethod
    def _resolved_base_url(cls) -> str | None:
        # The SDK appends /v1 itself; None preserves its default endpoint.
        return configured_base_url(cls.PROVIDER_ID, None)

    async def _close_client(self) -> None:
        # AsyncAnthropic uses .close(), not .aclose() like httpx.
        await self._client.close()

    async def list_models(self) -> list[dict[str, object]]:
        """Anthropic exposes models via `client.models.list()`. Each
        entry surfaces `id`, `display_name`, `created_at`. Iterated (not
        awaited once) so the SDK auto-paginates: a single await yields
        only page 1 (default 20), and this cache is `models use`'s
        validation source of truth — truncation rejects real models."""
        return [
            {
                "id": m.id,
                "display_name": m.display_name,
                "created_at": str(m.created_at),
            }
            async for m in self._client.models.list(limit=100)
        ]

    # ---------- serialize_history hooks (called by BaseChatProvider) ----------

    def _encode_message(self, msg: Message) -> dict[str, object] | None:
        if isinstance(msg, OutputResultMessage):
            return self._encode_message(output_result_to_message(msg))
        if isinstance(msg, SystemMessage):
            # Skipped here — system content rides outside the messages
            # array. `build_request()` reads it via `_extract_system_text`.
            return None
        if isinstance(msg, UserMessage):
            return {"role": "user", "content": _content_to_anthropic(msg.content)}
        if isinstance(msg, AssistantMessage):
            return {"role": "assistant", "content": _assistant_blocks(msg)}
        if isinstance(msg, ToolResultMessage):
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        **({"is_error": True} if msg.is_error else {}),
                        "content": _content_to_anthropic(msg.content),
                    }
                ],
            }
        log.warning("anthropic: dropping unknown message type %r", type(msg).__name__)
        return None

    # ---------- request flow ----------

    def thinking_params(self, thinking: Thinking) -> dict[str, object]:
        """Extended thinking is a token budget; `max_tokens` grows by it
        so the answer keeps its whole allowance. "off" sends no block —
        thinking is off unless asked for."""
        budget = THINKING_BUDGETS.get(thinking)
        if budget is None:
            return {}
        return {
            "thinking": {"type": "enabled", "budget_tokens": budget},
            "max_tokens": _DEFAULT_MAX_TOKENS + budget,
        }

    def _output_tool_choice(
        self, name: str, *, thinking: Thinking | None
    ) -> dict[str, object]:
        params = self.thinking_params(thinking) if thinking is not None else {}
        config = params.get("thinking", {})
        assert isinstance(config, Mapping)
        mode = config.get("type")
        if mode not in (None, "disabled"):
            return {"type": "auto", "disable_parallel_tool_use": True}
        return {"type": "tool", "name": name, "disable_parallel_tool_use": True}

    def build_request(
        self,
        history: Sequence[Message],
        tools: ToolSchemas,
        *,
        metadata: TurnMetadata | None = None,
        thinking: Thinking | None = None,
        output_spec: OutputSpec[object] | None = None,
    ) -> dict[str, object]:
        if output_spec is not None:
            self.validate_output_spec(output_spec, thinking=thinking)
            history = self._structured_history(history, output_spec)
        am_messages = self.serialize_history(history, metadata=metadata)
        system = _extract_system_text(history)
        payload: dict[str, object] = {
            "model": self.model,
            "max_tokens": _DEFAULT_MAX_TOKENS,
            "messages": am_messages,
        }
        if thinking is not None:
            payload.update(self.thinking_params(thinking))
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        config = payload.get("thinking", {})
        max_tokens = payload["max_tokens"]
        assert isinstance(config, Mapping) and isinstance(max_tokens, int)
        if config.get("budget_tokens", 0) >= max_tokens:
            raise ProviderConfigurationError(
                "max_output_tokens must exceed the thinking budget"
            )
        if system:
            # Anthropic's `system` accepts a list of text blocks; a
            # `cache_control` on the trailing block caches the whole
            # system for 5 min — the cross-wake anchor.
            payload["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": EPHEMERAL_CACHE_CONTROL,
                }
            ]
        if output_spec is not None:
            payload["tools"] = [_tool_to_anthropic(output_spec.tool())]
        elif tools:
            payload["tools"] = [_tool_to_anthropic(t) for t in tools]

        # Forced tool use conflicts with extended thinking. Auto remains valid
        # there; the completed reply is still required to contain one envelope.
        if output_spec is not None:
            payload["tool_choice"] = self._output_tool_choice(
                output_spec.function_name, thinking=thinking
            )
        return payload

    async def _chat(
        self,
        history: Sequence[Message],
        tools: ToolSchemas,
        *,
        metadata: TurnMetadata | None = None,
        thinking: Thinking | None = None,
        output_spec: OutputSpec[object] | None = None,
        on_request: RequestObserver | None = None,
    ) -> AssistantMessage:
        from anthropic import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        )

        payload = self.build_request(
            history,
            tools,
            metadata=metadata,
            thinking=thinking,
            output_spec=output_spec,
        )
        self._notify_request(payload, on_request)

        try:
            # build_request always supplies model, messages and max_tokens and never streams.
            params = cast("MessageCreateParamsNonStreaming", payload)
            resp = await self._client.messages.create(**params)
        except (APIConnectionError, APITimeoutError) as e:
            raise ProviderTransientError(f"transport: {describe(e)}") from e
        except RateLimitError as e:
            raise ProviderTransientError(
                f"rate limited: {e}",
                status_code=e.status_code,
                retry_after=retry_after_seconds(e.response.headers.get("retry-after")),
            ) from e
        except APIStatusError as e:
            text = (e.message or "")[:500]
            if e.status_code in (408, 409) or e.status_code >= 500:
                log.debug(
                    "HTTP %s (transient): %s",
                    e.status_code,
                    text,
                    extra={
                        "event": "provider.http_failed",
                        "http_status": e.status_code,
                    },
                )
                raise ProviderTransientError(
                    f"HTTP {e.status_code}: {text}",
                    status_code=e.status_code,
                    retry_after=retry_after_seconds(
                        e.response.headers.get("retry-after")
                    ),
                ) from e
            log.debug(
                "HTTP %s (permanent): %s",
                e.status_code,
                text,
                extra={"event": "provider.http_failed", "http_status": e.status_code},
            )
            raise ProviderPermanentError(
                f"HTTP {e.status_code}: {text}", status_code=e.status_code
            ) from e

        try:
            return _from_anthropic_response(resp)
        except ProviderTransientError as exc:
            # Preserve the rejected response for diagnostics without serializer warnings.
            raw = resp.model_dump(warnings=False)
            reply = AssistantMessage(
                "",
                [],
                _STOP_REASON_MAP.get(raw.get("stop_reason", ""), FinishReason.STOP),
                refused=raw.get("stop_reason") == "refusal",
                usage=_parse_anthropic_usage(resp),
                response_id=str(raw.get("id") or ""),
                response_model=str(raw.get("model") or ""),
                raw=raw,
                decode_error=str(exc),
            )
            if output_spec is None:
                exc.reply = reply
                raise
            return reply


# ---------- request translation (DTO → Anthropic blocks) ----------


def _mark_tool_result(entry: Mapping[str, object]) -> dict[str, object]:
    """Copy the wrapper and marked block without mutating the history."""
    blocks = entry["content"]
    assert isinstance(blocks, list)
    content = blocks.copy()
    content[-1] = {**content[-1], "cache_control": EPHEMERAL_CACHE_CONTROL}
    return {**entry, "content": content}


def _extract_system_text(history: Sequence[Message]) -> str:
    """Concatenate all `SystemMessage` content into the single string
    Anthropic's top-level `system` field expects. Empty when no system
    messages are present."""
    return "\n\n".join(
        m.content for m in history if isinstance(m, SystemMessage) and m.content
    )


def _content_to_anthropic(
    content: str | list[ContentBlock] | None,
) -> str | list[dict[str, object]]:
    """User / tool-result content (`str` or list of `ContentBlock`) →
    Anthropic content (string or block list). Block dispatch is the
    shared `wire.encode_content`; only the image part shape and the
    empty fallback are ours."""
    return encode_content(
        content,
        image_part=anthropic_image_part,
        empty=_EMPTY_CONTENT,
        label="anthropic",
    )


def _assistant_blocks(msg: AssistantMessage) -> list[dict[str, object]]:
    """`AssistantMessage` (text + tool_calls) → Anthropic content blocks."""
    content = msg.vendor_extra.get("anthropic", {}).get("content")
    if isinstance(content, (list, tuple)) and content:
        # Preserve signed blocks and their order, including redacted thinking.
        # https://platform.claude.com/docs/en/build-with-claude/thinking
        return deepcopy(list(content))
    blocks: list[dict[str, object]] = []
    if msg.content:
        blocks.append({"type": "text", "text": msg.content})
    for tc in msg.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.id or f"auto_{uuid.uuid4().hex[:8]}",
                "name": tc.name,
                "input": tc.arguments,
            }
        )
    if not blocks:
        # Anthropic rejects empty assistant content arrays.
        blocks.append(_EMPTY_TEXT_BLOCK)
    return blocks


def _tool_to_anthropic(tool: Mapping[str, object]) -> dict[str, object]:
    """Local tool schema → Anthropic `tools=` entry. The shape happens to
    match our local format almost verbatim — `input_schema` is the same key."""
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "input_schema": tool.get("input_schema")
        or {"type": "object", "properties": {}},
    }


# ---------- response translation (Anthropic → AssistantMessage) ----------


def _from_anthropic_response(resp: "AnthropicMessage") -> AssistantMessage:
    """Anthropic `Message` (Pydantic model) → `AssistantMessage`.

    Public text and tool calls are normalized; signed thinking stays in
    vendor metadata so tool continuations can replay the original blocks.
    The full payload is also preserved on `.raw` for trace inspection."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    blocks = resp.content or []
    if not isinstance(blocks, list):
        raise ProviderTransientError("invalid response: content must be a list")
    for block in blocks:
        bt = getattr(block, "type", None)
        if not isinstance(bt, str) or not bt:
            raise ProviderTransientError("invalid response: malformed content block")
        if bt == "text":
            text = getattr(block, "text", "") or ""
            if not isinstance(text, str):
                raise ProviderTransientError("invalid response: text must be a string")
            text_parts.append(text)
        elif bt == "tool_use":
            call_id = getattr(block, "id", None)
            name = getattr(block, "name", None)
            arguments = getattr(block, "input", None)
            if (
                not isinstance(call_id, str)
                or not call_id
                or not isinstance(name, str)
                or not name
                or not isinstance(arguments, dict)
            ):
                # Inventing an ID would break pairing with signed-content replay.
                raise ProviderTransientError("invalid response: malformed tool use")
            if any(call.id == call_id for call in tool_calls):
                raise ProviderTransientError("invalid response: duplicate tool use ID")
            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=arguments,
                )
            )

    stop_raw = getattr(resp, "stop_reason", None) or "end_turn"
    finish = _STOP_REASON_MAP.get(stop_raw, FinishReason.STOP)
    raw_dict = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    content = raw_dict.get("content") or []
    refused = stop_raw == "refusal" or any(b.get("type") == "refusal" for b in content)
    if not (any(text_parts) or tool_calls or refused) and finish == FinishReason.STOP:
        raise ProviderTransientError("invalid response: missing assistant output")
    vendor_extra: dict[str, dict[str, object]] = {}
    if any(b.get("type") in ("thinking", "redacted_thinking") for b in content):
        vendor_extra["anthropic"] = {"content": deepcopy(content)}

    return AssistantMessage(
        content="\n".join(text_parts),
        tool_calls=tool_calls,
        finish_reason=finish,
        usage=_parse_anthropic_usage(resp),
        response_id=str(getattr(resp, "id", "") or ""),
        response_model=str(getattr(resp, "model", "") or ""),
        raw=raw_dict,
        refused=refused,
        vendor_extra=vendor_extra,
    )


def _parse_anthropic_usage(resp: object) -> Usage:
    """Anthropic's `usage` block → normalized `Usage`.

    Anthropic reports the three input components disjointly:
      - `input_tokens`               — fresh, neither cached nor cache-creation
      - `cache_read_input_tokens`    — cache hit
      - `cache_creation_input_tokens` — written to cache (still billed as input)

    Total input is the SUM of all three. Our normalized `Usage` follows
    OpenAI semantics where `prompt_tokens` is the full input and the
    engine derives `new = total - cached - created`, so we sum them
    here. Earlier code took only `input_tokens`, which mis-displayed
    cold turns as "0.6k" when the real total was ~19k."""
    u = getattr(resp, "usage", None)
    if u is None:
        return Usage()
    fresh = token_count(getattr(u, "input_tokens", 0))
    cached = token_count(getattr(u, "cache_read_input_tokens", 0))
    created = token_count(getattr(u, "cache_creation_input_tokens", 0))
    return Usage(
        prompt_tokens=fresh + cached + created,
        completion_tokens=token_count(getattr(u, "output_tokens", 0)),
        cached_tokens=cached,
        cache_creation_tokens=created,
    )
