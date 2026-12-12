"""Decode a generic structured reply without knowing any agent tool semantics."""

from typing import Literal

from physiclaw.common.text import strict_json as strict_json
from physiclaw.common.text import validate_json_value
from physiclaw.contract.dto import AssistantMessage, FinishReason
from physiclaw.contract.structured import (
    OutputSpec,
    StructuredCompletion,
    StructuredFailure,
)


def decode_completion[T](
    reply: AssistantMessage,
    spec: OutputSpec[T],
    *,
    transport: Literal["tool", "native"] = "tool",
) -> StructuredCompletion[T]:
    if reply.refused or reply.finish_reason == FinishReason.CONTENT_FILTER:
        failure = StructuredFailure("refusal", "Provider refused this generation")
    elif reply.finish_reason == FinishReason.LENGTH:
        failure = StructuredFailure(
            "truncation", "Provider truncated the output; nothing was accepted"
        )
    elif reply.finish_reason == FinishReason.ERROR:
        failure = StructuredFailure("format", "Provider generation failed")
    elif reply.decode_error:
        failure = StructuredFailure("format", reply.decode_error)
    else:
        try:
            if transport == "native":
                if reply.tool_calls:
                    raise ValueError("Native output must not contain tool calls")
                data = strict_json(reply.content)
            else:
                if len(reply.tool_calls) != 1:
                    raise ValueError("Expected exactly one output function call")
                call = reply.tool_calls[0]
                if call.name != spec.function_name or not call.id:
                    raise ValueError(
                        f"Expected {spec.function_name} with a provider call ID"
                    )
                # SDKs that decode arguments themselves bypass strict_json.
                data = call.arguments
                validate_json_value(data)
            value = spec.decoder(data)
            return StructuredCompletion(reply, value=value)
        except (ValueError, TypeError, RecursionError) as exc:
            failure = StructuredFailure("format", str(exc))
    return StructuredCompletion(reply, failure=failure)
