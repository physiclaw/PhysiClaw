"""P3: real tool ingress, independent inputs, arbitration and no-op parity."""

import asyncio
import base64
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver import MCPServer

from physiclaw.agent.engine import assemble, engine, mcp_tool
from physiclaw.agent.engine.builtin_tool import schemas as _schemas
from physiclaw.agent.engine.dispatch import dispatch
from physiclaw.agent.engine.facts import FactualState
from physiclaw.agent.engine.loop import _advance, drive
from physiclaw.agent.engine.provenance import PluginBinding
from physiclaw.agent.engine.session import Session
from physiclaw.agent.runtime.hook import Trigger
from physiclaw.agent.runtime.sentinel import DONE
from physiclaw.common.listing import KINDS, LISTING_HEADER
from physiclaw.common.verdict import MACRO_OK_META
from physiclaw.contract.decision import ActionCandidate
from physiclaw.contract.dto import (
    AssistantMessage,
    ImageBlock,
    Message,
    TextBlock,
    ToolResultMessage,
    UserMessage,
)
from physiclaw.contract.observation import OBSERVATION_META, read_observation
from physiclaw.contract.plugin import PluginServices, ProposedTurn
from physiclaw.core.orchestration import GestureResult, ViewResult
from physiclaw.core.server import tools
from physiclaw.core.server.mcp import GESTURE_HINTS
from physiclaw.decision.plugin import DecisionPlugin
from tests.agent.engine.engine_fakes import (
    FakeProvider,
    _arbitration_run,
    _asst,
    _llm,
    _mk_run,
    _registry,
    _reply,
    _tc,
    _turn_metadata,
    mcp_calls,
)


def tap_schema():
    return {
        "name": "tap",
        "input_schema": {
            "type": "object",
            "properties": {
                "bbox": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {"type": "number"},
                },
            },
            "required": ["bbox"],
        },
    }


@pytest.mark.parametrize("warning", [None, "⚠ camera: frame is blurry"])
async def test_real_server_client_and_dispatch_preserve_a_single_view(
    observation_blocks, mocker, warning
):
    blocks = observation_blocks()
    jpeg = base64.b64decode(blocks[0]["data"])
    action_text = "Tapped | screen: changed"
    if warning is not None:
        action_text += "\n" + warning
    rig = mocker.Mock(
        enabled_detectors=("text", "icon"),
        peek=mocker.Mock(
            return_value=ViewResult(jpeg, blocks[1]["text"], 123.0, warning)
        ),
        screenshot=mocker.Mock(return_value=(jpeg, blocks[1]["text"])),
        tap=mocker.Mock(
            return_value=GestureResult(
                action_text, jpeg, blocks[1]["text"], warning=warning
            )
        ),
    )
    server = MCPServer("test")
    tools.register(server, rig)
    mocker.patch("physiclaw.common.dumps.save_tool_call")
    client = mcp_tool.McpClient()
    mocker.patch.object(client, "_session", server)
    run = _mk_run(
        mcp=client,
        schema_by_name={
            "peek": {"name": "peek", "input_schema": {"type": "object"}},
            "tap": tap_schema(),
        },
    )
    session = Session()

    first = await dispatch(run, session, _tc("peek", tcid="peek"), 0)
    before = session.facts.observation
    assert before is not None
    assert before.quality_warning == warning
    assert session.facts.observation_issue == ("unreliable_view" if warning else None)
    tapped = await dispatch(
        run, session, _tc("tap", {"bbox": [0.1, 0.2, 0.3, 0.4]}, tcid="tap"), 1
    )
    after = session.facts.observation
    assert after is not None
    assert after.quality_warning == warning
    assert session.facts.observation_issue == ("unreliable_view" if warning else None)

    assert before.id != after.id
    assert after.frame.data == jpeg
    assert after.icons[0].bbox == (0.1, 0.2, 0.3, 0.4)
    assert after.ocr[0].label == "搜索"
    assert before.source == after.source == "camera"
    assert after.captured_at is None
    assert not first.is_error and not tapped.is_error
    assert any(isinstance(block, ImageBlock) for block in first.content)
    if warning is not None:
        assert any(
            warning in getattr(block, "text", "").splitlines()
            for block in first.content
        )
    assert [e.tool for e in session.facts.events] == ["peek", "tap"]
    assert session.facts.events[-1].changed is True
    assert (
        session.facts.events[-1].result_text == f"{action_text} {GESTURE_HINTS['tap']}"
    )
    assert session.facts.events[-1].observation_id == after.id
    rig.tap.assert_called_once_with([0.1, 0.2, 0.3, 0.4], observe="peek")
    screenshot = read_observation(await client.call_tool("screenshot", {}))
    assert screenshot is not None
    assert screenshot.source == "screenshot"
    assert screenshot.id not in {before.id, after.id}


async def test_dispatch_keeps_completed_tap_and_view_when_cleanup_park_fails(
    wired_mcp_server, mocker, caplog
):
    import numpy as np
    from mcp import Client

    from physiclaw.agent.engine.output import ActionCatalog
    from physiclaw.core.hardware.frame_reader import PublishedFrame

    phone = wired_mcp_server.physiclaw
    arm = phone.rig.arm
    frame = np.full((120, 80, 3), 80, dtype=np.uint8)
    frame[40:70, 20:60] = 220
    mocker.patch.object(
        phone.perception, "cropped_snapshot", return_value=PublishedFrame(frame, 123.0)
    )
    mocker.patch.object(
        phone.perception, "detect", return_value=(LISTING_HEADER, frame)
    )

    def after_tap():
        # The arm parks for the photo. Only the redundant cleanup move fails.
        arm.rapid_to.side_effect = [None, RuntimeError("arm jammed")]

    arm.tap.side_effect = after_tap
    session = Session()
    async with Client(wired_mcp_server.mcp) as connection:
        client = mcp_tool.McpClient()
        client._session = connection.session
        catalog = ActionCatalog.compile(
            await client.list_tools(), [], max_scratchpad=32
        )
        run = _mk_run(mcp=client, tool_schemas=catalog.tools)
        call = _tc("tap", {"bbox": [0.1, 0.2, 0.3, 0.4]})

        result = await dispatch(run, session, call, 0)

    arm.tap.assert_called_once()
    assert "auto-park failed" in caplog.text
    assert not result.is_error
    assert session.facts.observation is not None
    (event,) = session.facts.events
    assert event.executed and not event.is_error and event.changed is False
    assert event.observation_id == session.facts.observation.id
    assert session.facts.observation.observed_after == 123.0
    assert not phone.rig.ready and not phone.rig.busy


@pytest.mark.parametrize(
    "kinds", [(), ("text",), ("icon",), KINDS], ids=["disabled", "ocr", "icons", "both"]
)
async def test_runtime_uses_header_only_mcp_views_across_turns(mocker, kinds):
    import numpy as np
    from mcp import Client

    from physiclaw.agent.engine.builtin_tool import build_registry
    from physiclaw.core.orchestration import perception
    from physiclaw.core.orchestration.observation import Grab
    from physiclaw.core.orchestration.rig import HardwareRig
    from physiclaw.core.server import app
    from physiclaw.core.vision.quality import QualityReport
    from physiclaw.core.vision.util import encode_view_jpeg

    bundle = app.build_server(rig=mocker.MagicMock(spec=HardwareRig))
    phone, server = bundle.physiclaw, bundle.mcp
    app.build_apps(ocr="text" in kinds, icons="icon" in kinds, bundle=bundle)

    load_icons = mocker.patch.object(perception, "IconDetector")
    load_icons.return_value.detect.return_value = []
    load_ocr = mocker.patch.object(perception, "OCRReader")
    load_ocr.return_value.read.return_value = []
    # A visible button occupies x=20..60, y=40..70 on a 100x200 screen.
    frame = np.full((200, 100, 3), 80, dtype=np.uint8)
    frame[40:70, 20:60] = 220
    report = QualityReport(sharpness=300, clip_pct=0, median_luma=80, p99_luma=220)
    before = Grab(frame, report, sharp=True, retuned=False)
    after = replace(before, frame=255 - frame)
    phone._observer.GESTURE_SETTLE_SECONDS = 0
    mocker.patch.object(
        phone._observer, "_acquire_frame", side_effect=[before, before, after]
    )
    press = mocker.patch.object(phone, "_press")

    bbox = [0.2, 0.2, 0.6, 0.35]
    provider = FakeProvider(
        [
            _reply(None, {"peek": {}}, call_id="see"),
            _reply(None, {"tap": {"bbox": bbox}}, call_id="press"),
            _reply(None, {"end_session": {"status": DONE, "recap": "done"}}),
        ]
    )
    local = build_registry({})
    session = Session()
    async with Client(server) as connection:
        client = mcp_tool.McpClient()
        client._session = connection.session
        assert server.instructions is not None
        run = _mk_run(
            provider,
            session=session,
            messages=assemble.build_initial_messages([], server.instructions),
            mcp=client,
            local_registry=local,
            tool_schemas=[*await client.list_tools(), *_schemas(local)],
        )
        await drive(run, session)

    assert session.sentinel_status == DONE
    press.assert_called_once_with(bbox, "tap")
    assert load_icons.call_count == (1 if "icon" in kinds else 0)
    assert load_icons.return_value.detect.call_count == (2 if "icon" in kinds else 0)
    assert load_ocr.call_count == (1 if "text" in kinds else 0)
    assert load_ocr.return_value.read.call_count == (2 if "text" in kinds else 0)
    assert session.facts.observation is not None
    assert session.facts.observation.detect == kinds
    assert session.facts.observation.elements == ()
    # Inspect the request after each action, including the post-tap frame.
    assert isinstance(run.rlog.write_native_request, Mock)
    requests = run.rlog.write_native_request.call_args_list
    assert len(requests) == 3
    for call, call_id, grab in zip(
        requests[1:], ("see", "press"), (before, after), strict=True
    ):
        messages = call.args[1]["messages"]
        parts = next(m["content"] for m in messages if m.get("tool_call_id") == call_id)
        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        assert grab.frame is not None
        expected = base64.b64encode(encode_view_jpeg(grab.frame)).decode()
        assert urls == [f"data:image/jpeg;base64,{expected}"]
        assert any(LISTING_HEADER in p.get("text", "").splitlines() for p in parts)


def test_camera_quality_warning_cannot_become_eligible_decision_evidence(
    observation_blocks,
):
    from physiclaw.contract.turn import ProgressSnapshot, ProgressStep
    from physiclaw.core.vision.quality import QualityMonitor, QualityReport
    from physiclaw.decision.context import project

    warning = QualityMonitor().observe(
        QualityReport(sharpness=1, clip_pct=0, median_luma=100, p99_luma=180)
    )
    assert warning is not None
    blocks = observation_blocks()
    blocks[0]["_meta"][OBSERVATION_META]["quality_warning"] = warning
    blocks.append({"type": "text", "text": warning})
    facts = FactualState()
    facts.observe(blocks, tool="peek")
    turn = facts.snapshot(
        schemas={"tap": tap_schema()},
        progress=ProgressSnapshot(
            "Open Maps", (ProgressStep("Open Maps", "in_progress"),)
        ),
    )
    projection = project(turn, metadata=_turn_metadata())
    assert facts.observation is not None
    assert facts.observation.quality_warning == warning
    assert "unreliable_view" in projection.blockers
    assert projection.request("bad-camera") is None
    # Reject only decision eligibility; the actual tool output is untouched.
    assert blocks[2]["text"] == warning
    facts.observe(observation_blocks(), tool="peek")
    assert facts.observation_issue is None


@pytest.mark.parametrize("history_enabled", [False, True])
async def test_four_pipeline_configurations_preserve_baseline_requests_and_actions(
    private_macro_run,
    mocker,
    observation_blocks,
    history_enabled,
):
    """For each playbook baseline, adding the real no-op decision changes nothing."""
    outcomes = []
    stamp = datetime(2026, 10, 19, 12, 0)
    mocker.patch.object(
        assemble,
        "dt",
        SimpleNamespace(datetime=SimpleNamespace(now=lambda: stamp)),
    )
    no_decision_api = mocker.patch("physiclaw.provider.make_decision_provider")

    async def run_configuration(facts_enabled):
        requests = []

        class CaptureProvider(FakeProvider):
            async def respond(self, messages, tools, *, metadata=None):
                requests.append(
                    (self.serialize_history(messages, metadata=metadata), tools.tool())
                )
                return await super().respond(messages, tools, metadata=metadata)

        peek = _reply({"summary": "observe"}, {"peek": {}}, call_id="model-peek")
        closing = _reply(
            {"summary": "finished"},
            {"end_session": {"status": DONE, "recap": "finished"}},
            call_id="end",
        )
        provider = CaptureProvider(([peek] if not history_enabled else []) + [closing])
        physical_calls = []

        async def call_tool(name, arguments, *, expires_at=None):
            physical_calls.append((name, deepcopy(arguments)))
            return observation_blocks()

        mcp = SimpleNamespace(call_tool=call_tool)
        mocker.patch.object(engine, "get_mcp", new=mocker.AsyncMock(return_value=mcp))
        mocker.patch.object(engine, "make_chat_provider", return_value=provider)
        mocker.patch.object(
            engine,
            "list_tools_cached",
            new=mocker.AsyncMock(
                return_value=[{"name": "peek", "input_schema": {"type": "object"}}]
            ),
        )
        bindings = []
        history = None
        if history_enabled:
            history = SimpleNamespace(
                session_setup=mocker.AsyncMock(return_value=None),
                advance=mocker.AsyncMock(
                    side_effect=[
                        ProposedTurn(
                            _asst(tool_calls=[_tc("peek", tcid="playbook-peek")])
                        ),
                        None,
                    ]
                ),
                aclose=mocker.AsyncMock(),
            )
            bindings.append(
                PluginBinding(
                    "playbook",
                    history,
                    "Playbook",
                    presentation="playbook",
                )
            )
        probe = DecisionPlugin()
        advance = mocker.spy(probe, "advance")
        setup = mocker.spy(probe, "session_setup")
        close = mocker.spy(probe, "aclose")
        if facts_enabled:
            bindings.append(PluginBinding("decision", probe, "Decision"))
        private_macro_run.load_plugins.return_value = tuple(bindings)

        outcome = await engine.run(
            [Trigger(description="private task and semantic context")],
            model_ref="fake/model",
        )

        assert outcome.status == DONE
        if facts_enabled:
            context = setup.call_args.args[0]
            assert isinstance(context, PluginServices)
            assert context.session_provider is provider
            assert not hasattr(context, "messages")
            snapshots = [call.args[0] for call in advance.call_args_list]
            assert len(snapshots) == (1 if history_enabled else 2)
            assert snapshots[-1].observation.ocr[0].label == "搜索"
            assert [e.tool for e in snapshots[-1].events if e.tool != "note"] == [
                "peek"
            ]
            assert not hasattr(snapshots[-1], "history")
            close.assert_awaited_once()
        if history is not None:
            history.advance.assert_awaited()
            assert not hasattr(history.advance.call_args.args[0], "messages")
            history.aclose.assert_awaited_once()
        outcomes.append((outcome.status, physical_calls, requests))

    for facts_enabled in (False, True):
        await run_configuration(facts_enabled)

    assert outcomes[0] == outcomes[1]
    no_decision_api.assert_not_called()


async def test_plain_frame_replaces_previous_screen_without_reusing_its_listing(
    observation_blocks, mcp_schemas, mocker
):
    session = Session()
    blocks = observation_blocks()
    session.facts.observe(blocks, tool="peek")
    assert session.facts.observation is not None
    frame = {key: value for key, value in blocks[0].items() if key != "_meta"}
    run = _mk_run(
        mcp=SimpleNamespace(call_tool=mocker.AsyncMock(return_value=[frame])),
        tool_schemas=mcp_schemas,
    )

    result = await dispatch(run, session, _tc("frame"), 1)

    assert not result.is_error
    assert isinstance(result.content[0], ImageBlock)
    assert session.facts.observation is None
    assert session.facts.events[-1].observation_id is None


async def test_unknown_or_missing_view_invalidates_prior_evidence(
    observation_blocks, mocker
):
    state = FactualState()
    blocks = observation_blocks()
    state.observe(blocks, tool="peek")
    current = state.observation
    run = _mk_run(
        mcp=SimpleNamespace(
            call_tool=mocker.AsyncMock(
                return_value=[{"type": "text", "text": "view unavailable"}]
            )
        ),
        schema_by_name={"tap": tap_schema()},
    )
    session = Session(facts=state)

    result = await dispatch(run, session, _tc("tap", {"bbox": [0.1, 0.2, 0.3, 0.4]}), 1)

    assert not result.is_error
    assert current is not None and state.observation is None
    assert state.observation_issue == "awaiting_view"
    state.observe(blocks, tool="peek")
    assert state.observation is None and state.observation_issue == "invalid_view"


async def test_corrupt_observation_does_not_discard_actual_tool_result(
    observation_blocks, mocker
):
    blocks = observation_blocks()
    blocks[0]["_meta"][OBSERVATION_META]["listing_sha256"] = "wrong"
    run = _mk_run(
        mcp=SimpleNamespace(call_tool=mocker.AsyncMock(return_value=blocks)),
        schema_by_name={"peek": {"name": "peek", "input_schema": {"type": "object"}}},
    )
    session = Session()

    result = await dispatch(run, session, _tc("peek"), 0)

    assert not result.is_error
    assert any(isinstance(block, ImageBlock) for block in result.content)
    assert session.facts.observation is None
    assert session.facts.observation_issue == "invalid_view"


def test_execution_journal_retains_receipts_and_redacts_context_writes():
    facts = FactualState()
    facts.record(
        _tc("note", {"summary": "LLM reasoning"}), turn=0, changed=None, failed=False
    )
    for i in range(20):
        arguments = {"bbox": [0.1, 0.2, 0.3, 0.4]}
        facts.record(_tc("tap", arguments), turn=i, changed=None, failed=False)
        arguments["bbox"][0] = 0.9
    assert len(facts.events) == 21
    assert facts.events[0].arguments == {}
    assert "LLM reasoning" not in repr(facts.events)
    assert facts.events[0].sequence == 1
    bbox = facts.events[-1].arguments["bbox"]
    assert isinstance(bbox, tuple) and bbox[0] == 0.1


@pytest.mark.parametrize(
    "bad", ["stale", "target", "bbox", "schema", "tool", "wrong_return"]
)
async def test_invalid_fact_proposal_yields_before_dispatch(
    observation_blocks, mocker, bad
):
    session = Session()
    session.facts.observe(observation_blocks(), tool="peek")
    observation = session.facts.observation
    assert observation is not None
    action = ActionCandidate(
        "tap",
        "Tap search",
        "tap",
        {"bbox": [0.1, 0.2, 0.3, 0.4]},
        observation.element_ref(observation.icons[0]),
    )
    if bad == "target":
        action = replace(action, target_ref="other:0")
    elif bad == "bbox":
        action = replace(action, arguments={"bbox": [0.5, 0.5, 0.6, 0.6]})
    elif bad == "schema":
        action = replace(action, arguments={})
    elif bad == "tool":
        action = replace(action, tool="not_a_tool")
    proposal: ProposedTurn | AssistantMessage = ProposedTurn.from_action(
        action, "old" if bad == "stale" else observation.id
    )
    if bad == "wrong_return":
        proposal = _asst(tool_calls=[_tc("tap", dict(action.arguments))])
    probe = SimpleNamespace(advance=mocker.AsyncMock(return_value=proposal))
    answer = _reply(None, {"peek": {}})
    chat = mocker.AsyncMock(return_value=answer)
    run = _arbitration_run(
        chat, plugins=(PluginBinding("decision", probe, "Decision"),)
    )
    run.schema_by_name = {"tap": tap_schema()}

    result = await _advance(run, session, _turn_metadata())

    assert result is not None
    assert result.binding.id == "physiclaw.llm" and result.message.tool_names() == [
        "note",
        "peek",
    ]
    chat.assert_awaited_once()
    assert not mcp_calls(run)


async def test_factual_proposal_is_one_host_bound_call_without_a_fabricated_note(
    observation_blocks, mocker
):
    session = Session()
    session.facts.observe(observation_blocks(), tool="peek")
    observed = session.facts.observation
    assert observed is not None
    proposal = ProposedTurn.from_action(
        ActionCandidate(
            "option-a",
            "Tap icon",
            "tap",
            {"bbox": [0.1, 0.2, 0.3, 0.4]},
            observed.element_ref(observed.icons[0]),
        ),
        observed.id,
    )
    probe = SimpleNamespace(advance=mocker.AsyncMock(return_value=proposal))
    chat = mocker.AsyncMock()
    run = _arbitration_run(
        chat,
        plugins=(PluginBinding("decision", probe, "Decision"),),
    )
    run.schema_by_name = {"tap": tap_schema()}

    result = await _advance(run, session, _turn_metadata())

    assert result is not None
    assert result.binding.id == "decision"
    assert result.message.tool_names() == ["tap"]
    assert result.message.content == ""
    assert result.message.tool_calls[0].id.startswith("call_")
    assert result.message.tool_calls[0].id != "option-a"
    chat.assert_not_awaited()


async def test_fact_plugin_mutation_and_exception_preserve_llm_fallback(
    observation_blocks, mocker
):
    session = Session()
    session.facts.observe(observation_blocks(), tool="peek")
    seen = []

    async def mutate(facts, *, metadata):
        seen.append(facts)
        facts.observation.elements[0].label = "changed"

    plugin = SimpleNamespace(advance=mocker.AsyncMock(side_effect=mutate))
    answer = _reply(None, {"peek": {}})
    chat = mocker.AsyncMock(return_value=answer)
    messages = [_asst(content="private main-model context")]
    run = _arbitration_run(
        chat,
        messages=messages,
        plugins=(PluginBinding("decision", plugin, "Decision"),),
    )

    result = await _advance(run, session, _turn_metadata())

    assert result is not None
    assert result.message.tool_names() == ["note", "peek"]
    assert session.facts.observation is not None
    assert session.facts.observation.icons[0].label == ""
    assert not hasattr(seen[0], "history")
    chat.assert_awaited_once()
    assert chat.call_args.args[0][0] is messages[0]
    assert chat.call_args.kwargs["metadata"] == _turn_metadata()


async def test_transport_retry_does_not_repeat_fact_arbitration(mocker):
    from physiclaw.common.provider_errors import ProviderTransientError

    plugin = SimpleNamespace(advance=mocker.AsyncMock(return_value=None))
    answer = _reply(None, {"peek": {}})
    chat = mocker.AsyncMock(side_effect=[ProviderTransientError("retry"), answer])
    run = _arbitration_run(
        chat,
        plugins=(PluginBinding("decision", plugin, "Decision"),),
        attempts=2,
    )

    result = await _advance(run, Session(), _turn_metadata())

    assert result is not None
    assert result.message.tool_names() == ["note", "peek"]
    plugin.advance.assert_awaited_once()
    assert chat.await_count == 2


async def test_fact_arbitration_cancellation_does_not_call_llm(mocker):
    plugin = SimpleNamespace(
        advance=mocker.AsyncMock(side_effect=asyncio.CancelledError)
    )
    chat = mocker.AsyncMock()
    run = _arbitration_run(
        chat, plugins=(PluginBinding("decision", plugin, "Decision"),)
    )
    with pytest.raises(asyncio.CancelledError):
        await _advance(run, Session(), _turn_metadata())
    chat.assert_not_awaited()


@pytest.mark.parametrize("blocked", [False, True])
async def test_fact_action_uses_common_guards_and_remains_visible_to_llm(
    observation_blocks, mocker, blocked
):
    session = Session()
    session.facts.observe(observation_blocks(), tool="peek")
    observation = session.facts.observation
    assert observation is not None
    proposal = ProposedTurn.from_action(
        ActionCandidate(
            "option",
            "Tap icon",
            "tap",
            {"bbox": [0.1, 0.2, 0.3, 0.4]},
            observation.element_ref(observation.icons[0]),
        ),
        observation.id,
    )
    probe = SimpleNamespace(advance=mocker.AsyncMock(side_effect=[proposal, None]))
    closing = _reply(
        {"summary": "finished"}, {"end_session": {"status": DONE, "recap": "finished"}}
    )
    provider = FakeProvider([closing])
    registry = _registry()
    history: list[Message] = []
    run = _mk_run(
        provider,
        local_registry=registry,
        tool_schemas=_schemas(registry),
        schema_by_name={
            **{s["name"]: s for s in _schemas(registry)},
            "tap": tap_schema(),
        },
        session=session,
        messages=history,
    )
    run.plugins = (PluginBinding("decision", probe, "Decision"), *run.plugins)
    guard = mocker.patch.object(
        session.guard,
        "should_block",
        side_effect=lambda name, args: "blocked" if blocked and name == "tap" else None,
    )

    await drive(run, session)
    history = _llm(run).messages

    assert session.sentinel_status == DONE and session.model_turns == 1
    assert session.active_plugin is None
    guard.assert_any_call("tap", {"bbox": [0.1, 0.2, 0.3, 0.4]})
    assert mcp_calls(run) == (
        [] if blocked else [("tap", {"bbox": [0.1, 0.2, 0.3, 0.4]})]
    )
    assert isinstance(history[0], UserMessage)
    assert isinstance(history[0].content, list)
    assert isinstance(history[0].content[0], TextBlock)
    assert isinstance(history[0].content[1], TextBlock)
    assert (
        history[0].content[0].text
        == f"Observed another producer's tap; executed={not blocked}; error={blocked}."
    )
    assert history[0].content[1].text == ("blocked" if blocked else "mcp-ok")
    assert not any(isinstance(m, ToolResultMessage) for m in history)


async def test_factual_view_precedes_llm_image_resizing(observation_blocks, mocker):
    from physiclaw.common.config import CONFIG
    from physiclaw.common.image import image_dimensions

    blocks = observation_blocks()
    mocker.patch.object(CONFIG.compact, "max_image_edge_px", 60)
    run = _mk_run(
        mcp=SimpleNamespace(call_tool=mocker.AsyncMock(return_value=blocks)),
        schema_by_name={"peek": {"name": "peek", "input_schema": {}}},
    )
    session = Session()

    result = await dispatch(run, session, _tc("peek"), 0)

    assert session.facts.observation is not None
    assert (
        session.facts.observation.frame.width,
        session.facts.observation.frame.height,
    ) == (80, 120)
    model_image = next(b for b in result.content if isinstance(b, ImageBlock))
    assert image_dimensions(base64.b64decode(model_image.data_b64)) == (40, 60)
    assert session.facts.observation.icons[0].bbox == (0.1, 0.2, 0.3, 0.4)


@pytest.mark.parametrize("ok", [False, None, True])
def test_only_verified_macro_results_can_supply_a_current_view(observation_blocks, ok):
    state = FactualState()
    blocks = [
        {"type": "text", "text": "macro summary", "_meta": {MACRO_OK_META: ok}},
        *observation_blocks(),
    ]

    state.observe(blocks, tool="run_macro")

    assert (state.observation is not None) is (ok is True)
    if ok is not True:
        assert state.observation_issue == "unverified_macro_view"
        state.observe(blocks[1:], tool="peek")
        assert state.observation is None
        assert state.observation_issue == "invalid_view"


def test_unrepresentable_action_evidence_does_not_escape_into_dispatch(
    observation_blocks,
):
    state = FactualState()
    state.observe(observation_blocks(), tool="peek")
    state.record(
        _tc("tap", {"unsupported": object()}), turn=0, changed=None, failed=False
    )
    assert state.observation is None
    assert state.observation_issue == "invalid_action_event"
    assert not state.events


@pytest.mark.parametrize("failure", ["setup", "close"])
async def test_fact_plugin_lifecycle_failure_preserves_llm_and_closes_once(
    private_macro_run, mocker, failure
):
    probe = SimpleNamespace(
        session_setup=mocker.AsyncMock(return_value=None),
        advance=mocker.AsyncMock(return_value=None),
        aclose=mocker.AsyncMock(),
    )
    getattr(
        probe, "session_setup" if failure == "setup" else "aclose"
    ).side_effect = RuntimeError("plugin failure")
    private_macro_run.load_plugins.return_value = (
        PluginBinding("decision", probe, "Decision"),
    )

    outcome = await engine.run([Trigger(description="task")], model_ref="fake/model")

    assert outcome.status == DONE
    assert isinstance(probe.session_setup.call_args.args[0], PluginServices)
    probe.aclose.assert_awaited_once()
    if failure == "setup":
        probe.advance.assert_not_awaited()


async def test_partial_sequence_result_is_not_reduced_to_transport_success(
    observation_blocks, mocker
):
    action = "1 tap ok — tapped\n2 long_press FAIL (stylus offline) | screen: changed"
    blocks = [{"type": "text", "text": action}, *observation_blocks()]
    run = _mk_run(
        mcp=SimpleNamespace(call_tool=mocker.AsyncMock(return_value=blocks)),
        schema_by_name={
            "sequence": {"name": "sequence", "input_schema": {"type": "object"}}
        },
    )
    session = Session()

    result = await dispatch(run, session, _tc("sequence", {"actions": []}), 0)

    assert not result.is_error
    event = session.facts.events[-1]
    assert not event.is_error and event.changed is True
    assert event.result_text == action
    assert session.facts.observation is not None
    assert event.observation_id == session.facts.observation.id


async def test_result_observer_failure_records_one_actual_attempt(
    observation_blocks, mocker
):
    observer = mocker.Mock(
        observe=mocker.Mock(side_effect=[RuntimeError("observer failed"), None])
    )
    run = _mk_run(
        mcp=SimpleNamespace(
            call_tool=mocker.AsyncMock(return_value=observation_blocks())
        ),
        schema_by_name={"peek": {"name": "peek", "input_schema": {"type": "object"}}},
    )
    run.policies.result_observers = [observer]
    session = Session()

    result = await dispatch(run, session, _tc("peek"), 0)

    assert not result.is_error
    assert isinstance(run.mcp.call_tool, AsyncMock)
    run.mcp.call_tool.assert_awaited_once()
    observer.observe.assert_called_once()
    assert len(session.facts.events) == 1
    assert not session.facts.events[0].is_error
    assert session.facts.observation is not None
    assert session.facts.events[0].observation_id == session.facts.observation.id
    assert "observer failed" not in (session.facts.events[0].result_text or "")


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("note", {"summary": ["private reasoning\nwith context\\and quotes'"]}),
        (
            "update_progress",
            {"steps": [{"content": "one", "status": "private\nreasoning"}]},
        ),
    ],
)
async def test_context_write_errors_never_expose_escaped_private_values(
    tool, arguments
):
    from physiclaw.agent.engine.builtin_tool import build_registry

    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=_schemas(registry))
    session = Session()

    result = await dispatch(run, session, _tc(tool, arguments), 0)

    assert result.is_error
    receipt = session.facts.events[-1]
    assert receipt.arguments == {} and receipt.result_text == "context update failed"
    assert receipt.executed is False
    assert "private" not in repr(receipt)


async def test_journal_keeps_receipts_but_only_latest_image(observation_blocks, mocker):
    run = _mk_run(
        mcp=SimpleNamespace(
            call_tool=mocker.AsyncMock(
                side_effect=[observation_blocks(), observation_blocks()]
            )
        ),
        schema_by_name={"peek": {"input_schema": {"type": "object"}}},
    )
    session = Session()
    await dispatch(run, session, _tc("peek"), 0)
    first = session.facts.snapshot(schemas={})

    await dispatch(run, session, _tc("peek"), 1)

    assert len(session.facts.events) == 2
    assert any(block["type"] == "image" for block in first.events[0].result_blocks)
    assert not any(
        block["type"] == "image" for block in session.facts.events[0].result_blocks
    )
    assert any(
        block["type"] == "image" for block in session.facts.events[1].result_blocks
    )
