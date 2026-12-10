"""Adapt Gemini's OpenAI-compatible chat endpoint to PhysiClaw messages and usage
records.

Tool continuations preserve thought signatures, and tool-result images are sent in
user messages.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace

import httpx

from physiclaw.contract.dto import (
    AssistantMessage,
    Message,
    Thinking,
    ToolResultMessage,
    Usage,
)
from physiclaw.contract.structured import OutputSpec
from physiclaw.provider.catalog import model_id
from physiclaw.provider.chat.history import NO_CACHE_MARKERS, EncodedMessage
from physiclaw.provider.chat.openai_compat import OpenAICompatibleProvider
from physiclaw.provider.chat.usage import token_count_or_none
from physiclaw.provider.chat.wire import (
    assistant_to_wire,
    tool_result_with_user_images,
)
from physiclaw.provider.client.http_errors import retry_after_seconds

# Documented escape hatch from Google's thought-signatures doc. Used
# when no captured signature is available for an outbound tool_call.
_SIG_BYPASS = "skip_thought_signature_validator"


# "Off" maps to the model's supported floor. Gemini 2.5 Pro requires at
# least 128 thinking tokens; Gemini 3/4 floors are selected per model below.
_BUDGETS_25 = {"off": 0, "low": 1024, "medium": 8192, "high": 24576}


class GoogleChatProvider(OpenAICompatibleProvider):
    PROVIDER_ID = "google"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

    def _retry_after(self, response: httpx.Response) -> float | None:
        delay = super()._retry_after(response)
        try:
            payload = response.json()
        except ValueError:
            return delay
        # The compatibility endpoint also returns list-wrapped RPC errors.
        for item in payload if isinstance(payload, list) else [payload]:
            error = item.get("error") if isinstance(item, dict) else None
            details = error.get("details") if isinstance(error, dict) else None
            for detail in details if isinstance(details, list) else []:
                if (
                    not isinstance(detail, dict)
                    or detail.get("@type") != "type.googleapis.com/google.rpc.RetryInfo"
                ):
                    continue
                value = detail.get("retryDelay")
                if isinstance(value, str) and re.fullmatch(
                    r"\d+(?:\.\d{1,9})?s", value
                ):
                    seconds = retry_after_seconds(value[:-1])
                    if seconds is not None:
                        delay = max(delay or 0.0, seconds)
        return delay

    def _tool_params(
        self, spec: OutputSpec[object] | None, *, thinking: Thinking | None
    ) -> dict[str, object]:
        if spec is not None:
            return {
                "tool_choice": {
                    "type": "function",
                    "function": {"name": spec.function_name},
                }
            }
        return super()._tool_params(spec, thinking=thinking)

    def thinking_params(self, thinking: Thinking) -> dict[str, object]:
        model = self.model
        if model.startswith(("gemini-3", "gemini-4-argon")):
            if thinking == "off":
                # Newer Flash models don't necessarily retain the original
                # Flash floor: 3.8 rejects minimal, as does Gemini 4 Argon.
                # Keep that setting limited to the documented model lines.
                minimal = model.startswith(
                    (
                        "gemini-3-flash",
                        "gemini-3.1-flash",
                        "gemini-3.5-flash",
                        "gemini-3.6-flash",
                    )
                )
                level = "minimal" if minimal else "low"
            elif thinking == "medium" and model.startswith("gemini-3-pro"):
                level = "low"
            else:
                level = thinking
            config: dict[str, str | int] = {"thinking_level": level}
        elif model.startswith("gemini-2.5"):
            budget = _BUDGETS_25[thinking]
            if "pro" in model:
                budget = max(budget, 128)
            config = {"thinking_budget": budget}
        else:
            return {}
        return {"extra_body": {"google": {"thinking_config": config}}}

    # Gemini ignores cache_control. Moving a marker to each newly superseded
    # result changes the prefix and can break implicit caching. Even stable
    # prefixes can miss (googleapis/python-genai#2064).
    CACHE_MARKERS = NO_CACHE_MARKERS

    async def list_models(self) -> list[dict[str, object]]:
        """Strip Gemini's `models/` id prefix so the user-facing form
        is uniform across providers (`gemini-2.5-flash`, not
        `models/gemini-2.5-flash`). The OpenAI shim accepts both forms
        on the chat side, so no re-prefixing is needed when sending."""
        raw = await super().list_models()
        return [{**m, "id": model_id(m).removeprefix("models/")} for m in raw]

    # ---------- request side: shim quirk overrides ----------

    def _encode_message(self, msg: Message) -> EncodedMessage:
        if isinstance(msg, ToolResultMessage):
            return tool_result_with_user_images(msg)
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            entry = assistant_to_wire(msg)
            sig = _signature(msg.vendor_extra.get("google")) or _SIG_BYPASS
            calls = entry["tool_calls"]
            assert isinstance(calls, list)
            calls[0]["extra_content"] = {
                "google": {"thought_signature": sig},
            }
            return entry
        return super()._encode_message(msg)

    # ---------- response side: capture signature for next turn ----------

    def _parse_usage(self, raw: Mapping[str, object]) -> Usage:
        usage = super()._parse_usage(raw)
        counters = raw.get("usage")
        if not isinstance(counters, dict):
            return usage
        prompt = token_count_or_none(counters.get("prompt_tokens"))
        completion = token_count_or_none(counters.get("completion_tokens"))
        total = token_count_or_none(counters.get("total_tokens"))
        # Require source counts: Usage's zero fallback also means unreported.
        if prompt is None or completion is None or total is None:
            return usage
        # The shim can include paid thinking only in total_tokens. An already
        # inclusive completion produces a zero difference and isn't counted twice.
        missing = max(0, total - prompt - completion)
        return replace(
            usage,
            completion_tokens=usage.completion_tokens + missing,
            reasoning_tokens=max(usage.reasoning_tokens, missing),
        )

    def _parse_response(self, raw: object) -> AssistantMessage:
        asst = super()._parse_response(raw)
        sig = _extract_thought_signature(raw) if isinstance(raw, dict) else None
        if sig:
            asst.vendor_extra.setdefault("google", {})["thought_signature"] = sig
        return asst


def _signature(fields: object) -> str | None:
    value = fields.get("thought_signature") if isinstance(fields, Mapping) else None
    return value if isinstance(value, str) and value else None


def _extra_signature(item: Mapping[str, object]) -> str | None:
    extra = item.get("extra_content")
    return _signature(extra.get("google")) if isinstance(extra, Mapping) else None


def _first_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Sequence) and value and isinstance(value[0], Mapping):
        return value[0]
    return None


def _extract_thought_signature(raw: Mapping[str, object]) -> str | None:
    """Locate the thought_signature in a Gemini OpenAI-shim response.

    When the response carries tool_calls the signature rides on the
    first one (`tool_calls[0].extra_content.google.thought_signature`);
    text-only responses put it on the message itself
    (`message.extra_content.google.thought_signature`).

    Also probes `tool_calls[0].function.thought_signature` as a
    defensive fallback — OpenClaw's `extractGoogleThoughtSignature`
    checks both paths, suggesting some shim variants stash it nested
    under `function`. Costs nothing and saves us from a silent miss
    if the shape changes.
    """
    choice = _first_mapping(raw.get("choices"))
    msg = choice.get("message") if choice is not None else None
    if not isinstance(msg, Mapping):
        return None
    call = _first_mapping(msg.get("tool_calls")) or {}
    return (
        _extra_signature(call)
        or _signature(call.get("function"))
        or _extra_signature(msg)
    )
