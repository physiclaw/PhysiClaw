"""Shared API infrastructure must not merge inference capabilities/contexts."""

from contextlib import aclosing
from dataclasses import replace

import pytest
from httpx import AsyncClient

from physiclaw.common.provider_errors import (
    ProviderConfigurationError,
    ProviderRequestError,
    ProviderTransientError,
)
from physiclaw.contract.decision import (
    ActionCandidate,
    DecisionAnswer,
    DecisionCapabilities,
    DecisionResult,
)
from physiclaw.provider.chat.base import BaseChatProvider
from physiclaw.provider.client.base import BaseAPIProvider
from physiclaw.provider.decision.base import BaseDecisionProvider
from physiclaw.provider.vendors.typesafe.decision import TypeSafeDecisionProvider
from tests.provider.decision_clock import deadline


class StubDecisionProvider(BaseDecisionProvider):
    PROVIDER_ID = "stubdecision"
    BASE_URL = "https://stub.example/v1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests = []

    @staticmethod
    def capabilities_for(model):
        return DecisionCapabilities(max_choices=2)

    async def _evaluate(self, request, *, deadline):
        self.requests.append((request, deadline))
        return DecisionResult(
            request.id,
            {q.id: DecisionAnswer(q.candidates[1].id) for q in request.questions},
            self.PROVIDER_ID,
            self.model,
            self.model,
        )


class StubChatProvider(BaseChatProvider):
    PROVIDER_ID = "stubdecision"
    BASE_URL = "https://stub.example/v1"


@pytest.mark.parametrize("adapter", [StubChatProvider, StubDecisionProvider])
@pytest.mark.parametrize(
    "invalid", [0, -1, True, "2", float("nan"), float("inf"), 10**400]
)
def test_invalid_transport_timeout_fails_before_credentials(
    adapter, invalid, monkeypatch
) -> None:
    monkeypatch.setattr(
        BaseAPIProvider,
        "credentials",
        lambda self: pytest.fail("unexpected credential lookup"),
    )
    with pytest.raises(
        ProviderConfigurationError, match="timeout must be finite and positive"
    ):
        adapter("model", timeout=invalid)


@pytest.mark.parametrize("adapter", [StubChatProvider, StubDecisionProvider])
@pytest.mark.parametrize("seconds", [1, 0.25])
async def test_positive_transport_timeout_reaches_client(
    adapter, seconds, monkeypatch
) -> None:
    monkeypatch.setenv("STUBDECISION_API_KEY", "fixture-only")

    async with aclosing(adapter("model", timeout=seconds)) as instance:
        assert instance._client.timeout.read == seconds


@pytest.fixture
async def provider(monkeypatch):
    monkeypatch.setenv("STUBDECISION_API_KEY", "fixture-only")
    instance = StubDecisionProvider("bounded-model")
    yield instance
    await instance.aclose()


async def test_shared_lifecycle_and_separate_capabilities(provider):
    assert isinstance(provider, BaseAPIProvider)
    assert issubclass(TypeSafeDecisionProvider, BaseDecisionProvider)
    assert not issubclass(TypeSafeDecisionProvider, BaseChatProvider)
    chat = StubChatProvider("chat-model")
    try:
        assert isinstance(chat, BaseAPIProvider)
        assert provider._client is not chat._client
        assert isinstance(provider._client, AsyncClient)
        assert isinstance(chat._client, AsyncClient)
        assert (
            provider._client.headers["authorization"]
            == chat._client.headers["authorization"]
        )
        assert chat._client.headers["content-type"] == "application/json"
        assert "content-type" not in provider._client.headers
        assert provider.ref == "stubdecision/bounded-model"
        assert chat.ref == "stubdecision/chat-model"
        for attribute in (
            "chat",
            "serialize_history",
            "usage_sink",
            "CACHE_MARKERS",
            "COLLAPSE",
        ):
            assert not hasattr(provider, attribute)
        assert not hasattr(chat, "evaluate")
        await provider.aclose()
        assert provider._client.is_closed
        assert not chat._client.is_closed
    finally:
        await chat.aclose()


async def test_generic_evaluate_adds_timing_without_inventing_scores(
    provider, decision_request
):
    limit = deadline()
    result = await provider.evaluate(decision_request, deadline=limit)
    assert provider.requests == [(decision_request, limit)]
    assert result.elapsed_seconds >= 0
    answer = result.answers["next_action"]
    assert answer.confidence is answer.probabilities is None
    assert result.usage.input_tokens is None


@pytest.mark.parametrize(
    "patch",
    [
        {"provider_id": "other-vendor"},
        {"requested_model_id": "other-requested-model"},
        {"request_id": "other-request"},
        {"answers": {"next_action": DecisionAnswer("invented-action")}},
    ],
)
async def test_generic_base_rejects_adapter_identity_and_choice_mismatch(
    provider, decision_request, monkeypatch, patch
):
    native = await provider._evaluate(decision_request, deadline=deadline())
    provider.requests.clear()

    async def broken(request, *, deadline):
        provider.requests.append(request)
        return replace(native, **patch)

    monkeypatch.setattr(provider, "_evaluate", broken)
    with pytest.raises(ProviderTransientError, match="malformed decision result"):
        await provider.evaluate(decision_request, deadline=deadline())
    assert len(provider.requests) == 1


async def test_generic_base_rejects_non_result(provider, decision_request, monkeypatch):
    async def broken(request, *, deadline):
        return None

    monkeypatch.setattr(provider, "_evaluate", broken)
    with pytest.raises(ProviderTransientError, match="malformed decision result"):
        await provider.evaluate(decision_request, deadline=deadline())


async def test_capability_gates_reject_only_current_request(
    provider, image_decision_request, decision_request
):
    with pytest.raises(ProviderRequestError, match="does not support images"):
        await provider.evaluate(image_decision_request, deadline=deadline())
    request = replace(
        image_decision_request,
        questions=(
            replace(
                image_decision_request.questions[0],
                candidates=(
                    *image_decision_request.questions[0].candidates,
                    ActionCandidate("a3", "Third alternative"),
                ),
            ),
        ),
    )
    with pytest.raises(ProviderRequestError, match="at most 2 choices"):
        await provider.evaluate(request, deadline=deadline())
    assert not provider.requests
    result = await provider.evaluate(decision_request, deadline=deadline())
    assert result.request_id == decision_request.id
    assert len(provider.requests) == 1


def test_decision_model_is_explicit_even_with_model_env(monkeypatch):
    monkeypatch.setenv("STUBDECISION_MODEL", "implicit-chat-default")
    with pytest.raises(ProviderConfigurationError, match="model ID is required"):
        StubDecisionProvider("")


async def test_sdk_cleanup_uses_common_idempotent_lifecycle(provider, monkeypatch):
    calls = []

    async def sdk_close():
        calls.append("sdk.close")

    monkeypatch.setattr(provider, "_close_client", sdk_close)
    await provider.aclose()
    await provider.aclose()
    assert calls == ["sdk.close"]
    assert provider._closed
    # The test hook used a fake SDK close; release the owned HTTP fixture too.
    await provider._client.aclose()
