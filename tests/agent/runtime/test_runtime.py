"""Runtime polling, readiness gating, hook isolation, and wake backoff.

Accepted mutation variants: log/error wording, type-only aliases/annotations,
equivalent falsy readiness/blip initialization, and a 5→6-second HTTP timeout
(the contract needs a bounded poll, not that exact deadline).
"""

from __future__ import annotations

import asyncio
import logging

import pytest
import respx

from physiclaw.agent.runtime import hook, runtime
from physiclaw.agent.runtime.contract import SessionOutcome
from physiclaw.agent.runtime.hook import Trigger
from physiclaw.agent.runtime.runtime import Runtime, _check_ready, _maybe_await
from physiclaw.common.config import CONFIG


@pytest.fixture(autouse=True)
def _reset(monkeypatch: pytest.MonkeyPatch) -> None:
    hook.clear()
    monkeypatch.setattr(runtime, "_client", None)
    monkeypatch.setenv("PHYSICLAW_SERVER", "http://test.host:8048")


# ---------- _maybe_await ----------


@pytest.mark.asyncio
async def test_maybe_await_returns_sync_value_unchanged() -> None:
    assert await _maybe_await("plain") == "plain"
    value: object = None
    assert await _maybe_await(value) is None


@pytest.mark.asyncio
async def test_maybe_await_awaits_coroutines() -> None:
    async def inner():
        return "from-coro"

    assert await _maybe_await(inner()) == "from-coro"


# ---------- _check_ready ----------


@pytest.mark.asyncio
async def test_check_ready_delegates_through_the_module_client(
    respx_mock: respx.MockRouter,
) -> None:
    # One end-to-end probe proving the delegate wiring: the module's
    # long-lived client (base_url from the server env) reaches the shared
    # `common.ready.check_ready`. Payload/error semantics (false, 4xx,
    # missing field) are pinned centrally in tests/common/test_ready.py.
    respx_mock.get("http://test.host:8048/api/status").respond(json={"ready": True})

    assert await _check_ready() is True


# ---------- Runtime construction + stop ----------


def test_runtime_init_with_defaults() -> None:
    r = Runtime(react=_done)

    assert r.interval == 1.0
    assert r.label == ""
    assert r._running is False


def test_runtime_init_with_custom_interval_and_label() -> None:
    r = Runtime(react=_done, interval=0.5, label="qwen-engine")

    assert r.interval == 0.5
    assert r.label == "qwen-engine"


def test_runtime_stop_flips_flag() -> None:
    r = Runtime(react=_done)
    r._running = True

    r.stop()

    assert r._running is False


# ---------- Runtime.start integration ----------


def _done(triggers: list[Trigger]) -> SessionOutcome:
    return SessionOutcome(status="DONE")


def _record_triggers(received: list[Trigger]):
    def react(triggers: list[Trigger]) -> SessionOutcome:
        received.extend(triggers)
        return _done(triggers)

    return react


def _stop_after_n(rt, n: int):
    """Build an async sleep stub that calls rt.stop() on the Nth call."""
    counter = {"n": 0}

    async def _sleep(_seconds):
        counter["n"] += 1
        if counter["n"] >= n:
            rt.stop()

    return _sleep, counter


@pytest.mark.asyncio
async def test_start_ready_calls_react_when_triggers_fire(mocker) -> None:
    react_calls: list[Trigger] = []

    rt = runtime.Runtime(
        react=_record_triggers(react_calls), interval=0.01, label="qwen"
    )
    sleep_stub, _ = _stop_after_n(rt, 3)
    mocker.patch.object(rt, "_sleep", side_effect=sleep_stub)
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(True))
    mocker.patch.object(runtime, "load_hooks")

    triggers = [Trigger(description="phone", source="phone")]
    mocker.patch.object(
        runtime,
        "check_hooks",
        side_effect=[triggers] + [[]] * 10,
    )

    await rt.start()

    assert react_calls == triggers


@pytest.mark.asyncio
async def test_start_skips_react_when_not_ready(mocker) -> None:
    react_spy = mocker.MagicMock()
    rt = runtime.Runtime(react=react_spy, interval=0.01)
    sleep_stub, _ = _stop_after_n(rt, 2)
    mocker.patch.object(rt, "_sleep", side_effect=sleep_stub)
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(False))
    mocker.patch.object(runtime, "load_hooks")
    check_spy = mocker.patch.object(runtime, "check_hooks")

    await rt.start()

    react_spy.assert_not_called()
    check_spy.assert_not_called()


@pytest.mark.asyncio
async def test_start_warns_only_once_per_blip(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    rt = runtime.Runtime(react=_done, interval=0.01)
    sleep_stub, _ = _stop_after_n(rt, 4)
    mocker.patch.object(rt, "_sleep", side_effect=sleep_stub)

    async def _bad_check():
        raise RuntimeError("server down")

    mocker.patch.object(runtime, "_check_ready", side_effect=_bad_check)
    mocker.patch.object(runtime, "load_hooks")
    mocker.patch.object(runtime, "check_hooks", return_value=[])

    with caplog.at_level(logging.WARNING, logger="physiclaw.agent.runtime.runtime"):
        await rt.start()

    warnings = [r for r in caplog.records if "status poll failed" in r.getMessage()]
    # Exactly one warning despite multiple failed polls.
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_start_logs_ready_transition(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    rt = runtime.Runtime(react=_done, interval=0.01, label="X")
    sleep_stub, _ = _stop_after_n(rt, 2)
    mocker.patch.object(rt, "_sleep", side_effect=sleep_stub)
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(True))
    mocker.patch.object(runtime, "load_hooks")
    mocker.patch.object(runtime, "check_hooks", return_value=[])

    with caplog.at_level(logging.INFO, logger="physiclaw.agent.runtime.runtime"):
        await rt.start()

    assert any("physiclaw ready=True" in r.getMessage() for r in caplog.records)
    assert any("[X]" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_start_exception_in_tick_logs_and_continues(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    rt = runtime.Runtime(react=_done, interval=0.01)
    sleep_stub, _ = _stop_after_n(rt, 3)
    mocker.patch.object(rt, "_sleep", side_effect=sleep_stub)
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(True))
    mocker.patch.object(runtime, "load_hooks")
    # Raise on first check, succeed afterwards so loop continues.
    call = {"n": 0}

    async def _check_hooks():
        call["n"] += 1
        if call["n"] == 1:
            raise RuntimeError("hook crashed")
        return []

    mocker.patch.object(runtime, "check_hooks", side_effect=_check_hooks)

    with caplog.at_level(logging.ERROR, logger="physiclaw.agent.runtime.runtime"):
        await rt.start()

    assert any(
        getattr(r, "event", None) == "runtime.tick_failed" for r in caplog.records
    )


@pytest.mark.asyncio
async def test_start_cancellation_propagates(mocker) -> None:
    rt = runtime.Runtime(react=_done, interval=0.01)

    async def _cancelled_check():
        raise asyncio.CancelledError

    mocker.patch.object(runtime, "_check_ready", side_effect=_cancelled_check)
    mocker.patch.object(runtime, "load_hooks")

    with pytest.raises(asyncio.CancelledError):
        await rt.start()

    assert rt._running is False


def _async_returning(value):
    async def _coro(*a, **kw):
        return value

    return _coro


@pytest.mark.asyncio
async def test_unproductive_sessions_back_off_the_wake_cadence(mocker) -> None:
    # STUCK/no-close streaks double the post-react cooldown (capped);
    # a DONE close resets it. A dead phone costs backoff windows, not a
    # full session per watchdog blip.
    outcomes = [
        SessionOutcome(status="STUCK"),
        SessionOutcome(status="STUCK"),
        SessionOutcome(status="DONE"),
    ]

    def _react(_triggers):
        return outcomes.pop(0)

    rt = runtime.Runtime(react=_react, interval=0.01)
    sleeps: list[float] = []

    async def _sleep(seconds):
        sleeps.append(seconds)
        if not outcomes and len(sleeps) >= 8:
            rt.stop()

    mocker.patch.object(rt, "_sleep", side_effect=_sleep)
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(True))
    mocker.patch.object(runtime, "load_hooks")
    trig = [Trigger(description="x", source="cron")]
    mocker.patch.object(
        runtime, "check_hooks", side_effect=[trig, trig, trig] + [[]] * 100
    )

    await rt.start()

    base = CONFIG.engine.react_cooldown_seconds
    cooldowns = [s for s in sleeps if s >= base]
    # streak 1 → base*2, streak 2 → base*4, DONE → reset to base.
    assert cooldowns == [base * 2, base * 4, base]
    assert rt._streak == 0


def _backoff_rt(mocker, react, *, stop_after: int):
    """A Runtime wired for backoff tests: ready, one cron trigger, and a
    sleep collector that stops the loop after `stop_after` sleeps."""
    rt = runtime.Runtime(react=react, interval=0.01)
    sleeps: list[float] = []

    async def _sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= stop_after:
            rt.stop()

    mocker.patch.object(rt, "_sleep", side_effect=_sleep)
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(True))
    mocker.patch.object(runtime, "load_hooks")
    trig = [Trigger(description="x", source="cron")]
    mocker.patch.object(runtime, "check_hooks", side_effect=[trig] + [[]] * 100)
    return rt, sleeps


@pytest.mark.asyncio
async def test_backoff_caps_at_cap_seconds(mocker) -> None:
    outcome = SessionOutcome(status="STUCK")
    rt, sleeps = _backoff_rt(mocker, lambda _t: outcome, stop_after=3)
    rt._streak = 50  # streak math must clamp, not overflow into hours

    await rt.start()

    assert max(sleeps) == runtime.BACKOFF_CAP_SECONDS


@pytest.mark.asyncio
async def test_session_without_a_close_backs_off(mocker) -> None:
    rt, sleeps = _backoff_rt(mocker, lambda _: SessionOutcome(), stop_after=3)

    await rt.start()

    assert rt._streak == 1
    assert max(sleeps) == 2 * CONFIG.engine.react_cooldown_seconds


async def _run_failures(mocker, count, cooldown):
    remaining = count
    sleeps = []

    def react(triggers):
        nonlocal remaining
        remaining -= 1
        if not remaining:
            rt.stop()
        return SessionOutcome(status="FAIL")

    async def sleep(seconds):
        sleeps.append(seconds)

    async def ready(client):
        return True

    hook.register(lambda: Trigger(description="retry", source="test"))
    rt = Runtime(react, interval=0.01)
    mocker.patch.object(runtime, "load_hooks")
    mocker.patch.object(runtime, "check_ready", side_effect=ready)
    mocker.patch.object(rt, "_sleep", side_effect=sleep)
    mocker.patch.object(CONFIG.engine, "react_cooldown_seconds", cooldown)
    try:
        await rt.start()
    finally:
        assert runtime._client is not None
        await runtime._client.aclose()
    return sleeps


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base, expected", [(0.0, 0.0), (6.0, 600.0), (1e-320, 600.0), (1e308, 600.0)]
)
async def test_regression_long_failure_streak_keeps_every_cooldown(
    mocker, caplog, base, expected
):
    import logging

    with caplog.at_level(logging.ERROR, logger="physiclaw.agent.runtime.runtime"):
        sleeps = await _run_failures(mocker, 1100, base)

    assert len(sleeps) == 2200
    assert sleeps[-2] == expected
    assert not caplog.records


@pytest.mark.asyncio
async def test_regression_invalid_hook_result_cannot_starve_a_valid_trigger(mocker):
    received: list[Trigger] = []
    hook.register(lambda: False)  # type: ignore[type-var]  # Exercise rejection of non-trigger results.
    hook.register(lambda: Trigger(description="valid", source="test"))
    rt = Runtime(_record_triggers(received), interval=0.01)
    sleeper, _ = _stop_after_n(rt, 1)
    mocker.patch.object(runtime, "load_hooks")
    mocker.patch.object(runtime, "_check_ready", side_effect=_async_returning(True))
    mocker.patch.object(rt, "_sleep", side_effect=sleeper)

    await rt.start()

    assert received == [Trigger(description="valid", source="test")]


@pytest.mark.parametrize(
    "interval", [-1.0, float("nan"), float("inf"), -float("inf"), True, 10**400]
)
def test_runtime_rejects_invalid_poll_interval(interval):
    with pytest.raises(ValueError, match="interval must be finite and non-negative"):
        Runtime(_done, interval=interval)


@pytest.mark.parametrize("interval", [0.0, 1e-320, 0.125, 1e308])
def test_runtime_accepts_finite_non_negative_poll_interval(interval):
    instance = Runtime(_done, interval=interval)

    assert instance.interval == interval


@pytest.mark.asyncio
async def test_start_preserves_readiness_across_blips_and_resumes(mocker, caplog):
    polls = [False, True, OSError("offline"), OSError("still offline"), True]
    received: list[Trigger] = []
    hook.register(lambda: Trigger(description="wake", source="phone"))
    rt = Runtime(_record_triggers(received), interval=0.125)
    sleeper, _ = _stop_after_n(rt, 7)
    mocker.patch.object(runtime, "load_hooks")
    ready = mocker.patch.object(runtime, "check_ready", side_effect=polls)
    mocker.patch.object(rt, "_sleep", side_effect=sleeper)

    with caplog.at_level(logging.DEBUG, logger=runtime.__name__):
        await rt.start()
    assert runtime._client is not None
    await runtime._client.aclose()

    assert ready.call_count == 5
    assert received == [Trigger(description="wake", source="phone")] * 2
    assert [r.args[0] for r in caplog.records if "physiclaw ready=" in r.msg] == [
        False,
        True,
    ]
    assert [r.args[0] for r in caplog.records if "triggers fired:" in r.msg] == [
        ["phone"],
        ["phone"],
    ]
    assert sum("status poll failed:" in r.msg for r in caplog.records) == 2
    assert sum("Server connection restored" in r.msg for r in caplog.records) == 1


@pytest.mark.asyncio
async def test_fresh_runtime_polls_with_its_cached_http_client(
    fresh_runtime_module, monkeypatch, respx_mock, caplog
):
    state = fresh_runtime_module(runtime, "_check_ready")
    route = respx_mock.get("http://test.host:8048/api/status").respond(
        json={"ready": True}
    )
    received: list[Trigger] = []
    hook.register(lambda: Trigger(description="wake", source="phone"))
    rt = state["Runtime"](_record_triggers(received), interval=0.125)
    sleeper, _ = _stop_after_n(rt, 4)
    monkeypatch.setitem(state, "load_hooks", lambda: None)
    monkeypatch.setattr(rt, "_sleep", sleeper)

    with caplog.at_level(logging.ERROR):
        await rt.start()

    assert route.call_count == 2
    assert received == [Trigger(description="wake", source="phone")] * 2
    assert not caplog.records


@pytest.mark.parametrize("phase", ["ready", "hooks"])
async def test_stop_during_check_does_not_start_react(mocker, phase):
    react = mocker.Mock()
    rt = Runtime(react)
    mocker.patch.object(runtime, "load_hooks")

    async def ready():
        if phase == "ready":
            rt.stop()
        return True

    async def hooks():
        rt.stop()
        return [Trigger(description="late", source="test")]

    mocker.patch.object(runtime, "_check_ready", side_effect=ready)
    mocker.patch.object(runtime, "check_hooks", side_effect=hooks)
    await rt.start()
    react.assert_not_called()


@pytest.mark.parametrize("seconds", [0, 600])
async def test_stop_wakes_runtime_sleep(seconds, mocker):
    from tests.timing_helpers import wait_for

    rt = Runtime(_done)
    entered = asyncio.Event()
    original_wait = rt._stopping.wait

    async def wait():
        entered.set()
        return await original_wait()

    mocker.patch.object(rt._stopping, "wait", side_effect=wait)
    sleeping = asyncio.create_task(rt._sleep(seconds))
    try:
        if seconds:
            await wait_for(entered.wait())
        rt.stop()
        await wait_for(sleeping)
    finally:
        sleeping.cancel()
        await asyncio.gather(sleeping, return_exceptions=True)
    rt.stop()
    assert rt._stopping.is_set()


async def test_stop_before_start_is_terminal(mocker):
    ready = mocker.patch.object(runtime, "_check_ready")
    mocker.patch.object(runtime, "load_hooks")
    rt = Runtime(mocker.Mock())
    rt.stop()
    await rt.start()
    ready.assert_not_called()
