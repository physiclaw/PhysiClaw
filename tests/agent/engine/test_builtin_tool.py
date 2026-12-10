"""Tests for `physiclaw.agent.engine.builtin_tool` — local tool handlers.

Handler tests cover input parsing, return strings, and session mutation.
Persistence regressions use real temporary files and dispatch to verify
model-facing errors; external dependencies are mocked where appropriate.

`schemas()` and `build_registry()` are exercised at the bottom for
the wire-format and ordering contract.

The changed-line mutation pass accepts 11 description/wording survivors.
Tests enforce validation, writes, state flags, and error results without
pinning every character of the model-facing descriptions and diagnostics.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from physiclaw.agent.engine import memory, scratchpad
from physiclaw.agent.engine.builtin_tool import (
    LocalTool,
    _handle_add_pitfall,
    _handle_append_log,
    _handle_create_job,
    _handle_end_session,
    _handle_finish_job,
    _handle_get_job,
    _handle_list_jobs,
    _handle_note,
    _handle_read_logs,
    _handle_read_memory,
    _handle_save_memory,
    _handle_skill_factory,
    _handle_update_memory,
    _handle_update_progress,
    _handle_wait,
    build_registry,
    schemas,
)
from physiclaw.agent.engine.dispatch import dispatch
from physiclaw.agent.engine.plan import Plan
from physiclaw.agent.engine.provenance import PluginBinding
from physiclaw.agent.engine.session import Session
from physiclaw.agent.engine.skill import Skill
from tests.agent.engine.engine_fakes import _mk_run, _tc


def test_session_default_state() -> None:
    s = Session()

    assert s.sentinel_status is None
    assert s.sentinel_recap == ""
    assert s.created_job_ids == set()
    assert isinstance(s.plan, Plan)
    assert s.scratchpad == ""


def test_session_default_plans_not_shared() -> None:
    a = Session()
    b = Session()

    a.plan.user_said = "hello"

    assert b.plan.user_said != "hello"


# ---------- _handle_note ----------


@pytest.mark.asyncio
async def test_note_handler_returns_summary_message() -> None:
    s = Session()

    out = await _handle_note(s, {"summary": "looking for Send button"})

    assert out == "noted: looking for Send button"


@pytest.mark.asyncio
async def test_note_handler_writes_scratchpad_when_provided() -> None:
    s = Session()
    handler = build_registry({})["note"].handler

    out = await handler(s, {"summary": "x", "scratchpad": "remember this"})

    assert isinstance(out, str)
    assert out.startswith("noted: x")
    assert "scratchpad updated" in out
    assert s.scratchpad == "remember this"


@pytest.mark.asyncio
async def test_note_handler_rejects_oversize_scratchpad_without_mutation() -> None:
    s = Session(scratchpad="previous")
    too_big = "x" * (scratchpad.MAX_CHARS + 1)
    handler = build_registry({})["note"].handler

    with pytest.raises(ValueError, match="Summarize before writing"):
        await handler(s, {"summary": "x", "scratchpad": too_big})

    assert s.scratchpad == "previous"


@pytest.mark.asyncio
async def test_note_handler_no_scratchpad_if_arg_omitted() -> None:
    s = Session()

    await _handle_note(s, {"summary": "x"})

    assert s.scratchpad == ""


# ---------- _handle_update_progress ----------


@pytest.mark.asyncio
async def test_update_progress_calls_plan_update() -> None:
    s = Session()

    out = await _handle_update_progress(s, {"user_said": "buy bananas"})

    assert out == "progress updated"
    assert s.plan.user_said == "buy bananas"


@pytest.mark.asyncio
async def test_update_progress_rejects_empty_update_without_mutation() -> None:
    s = Session()
    before = s.plan.snapshot()
    handler = build_registry({})["update_progress"].handler

    with pytest.raises(ValueError, match="update needs at least one"):
        await handler(s, {})

    assert s.plan.snapshot() == before


# ---------- _handle_append_log / _handle_save_memory ----------


@pytest.mark.asyncio
async def test_append_log_calls_memory_append_log(mocker) -> None:
    spy = mocker.patch("physiclaw.agent.engine.memory.append_log")

    out = await _handle_append_log(Session(), {"entry": "did stuff"})

    assert out == "log appended"
    spy.assert_called_once_with("did stuff")


@pytest.mark.asyncio
async def test_save_memory_calls_memory_save_fact(mocker) -> None:
    spy = mocker.patch("physiclaw.agent.engine.memory.save_fact")

    s = Session()
    out = await _handle_save_memory(s, {"text": "user prefers metric"})

    assert out.startswith("saved: 'user prefers metric'")
    assert "## memory.md (now)" in out  # echoes the full current store
    spy.assert_called_once_with("user prefers metric")
    assert s.saved_memory is True  # satisfies the pre-close memory-cue gate


@pytest.mark.asyncio
async def test_save_memory_echoes_full_updated_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No mocking — a real write, then the result echoes the whole store so the
    # agent sees the current memory without a re-read (wake snapshot is stale).
    # memory.MEMORY_* are import-bound module constants, so re-point them to tmp
    # (like test_memory's _memory_paths) — else the real write leaks across tests.
    mem = tmp_path / "mem"
    mem.mkdir()
    monkeypatch.setattr(memory, "MEMORY_DIR", mem)
    monkeypatch.setattr(memory, "MEMORY_FILE", mem / "memory.md")

    s = Session()
    await _handle_save_memory(s, {"text": "fact one"})
    out = await _handle_save_memory(s, {"text": "fact two"})

    assert "## memory.md (now)" in out
    assert "fact one" in out and "fact two" in out  # full store, both facts


@pytest.mark.asyncio
async def test_save_memory_nudges_to_consolidate_over_soft_cap(
    mem_paths, monkeypatch
) -> None:
    monkeypatch.setattr(memory, "SOFT_CAP_CHARS", 10)

    out = await _handle_save_memory(Session(), {"text": "x" * 2500})

    assert "update_memory" in out and "2500" in out  # curation nudge surfaced


@pytest.mark.parametrize("text", ["", " ", "\n\t", "\u2000\u2028"])
async def test_regression_save_memory_blank_text_does_not_satisfy_checkpoint(
    mem_paths, text
) -> None:
    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=schemas(registry))
    session = Session(memory_cues=["remember: use metric units"])

    result = await dispatch(run, session, _tc("save_memory", {"text": text}), 0)

    assert result.is_error is True
    assert session.saved_memory is False
    assert not memory.MEMORY_FILE.exists()


@pytest.mark.parametrize("text", ["", " ", "\n\t", "\u2000\u2028"])
async def test_regression_append_log_blank_entry_returns_error(mem_paths, text) -> None:
    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=schemas(registry))

    result = await dispatch(run, Session(), _tc("append_log", {"entry": text}), 0)

    assert result.is_error is True
    assert list(mem_paths.glob("*.md")) == []


@pytest.mark.parametrize(
    "name, field", [("save_memory", "text"), ("append_log", "entry")]
)
@pytest.mark.parametrize("text", ["", " \n\t"])
async def test_blank_persistence_handlers_raise_without_writing(
    mem_paths, name, field, text
) -> None:
    session = Session(saved_memory=True)
    handler = build_registry({})[name].handler

    with pytest.raises(ValueError, match=f"{field} must not be blank"):
        await handler(session, {field: text})

    assert session.saved_memory is True
    assert list(mem_paths.glob("*.md")) == []


async def test_save_memory_storage_failure_does_not_mark_fact_saved(
    mem_paths, mocker
) -> None:
    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=schemas(registry))
    session = Session()
    mocker.patch.object(memory, "save_fact", side_effect=OSError("disk full"))

    result = await dispatch(
        run, session, _tc("save_memory", {"text": "use metric units"}), 0
    )

    assert result.is_error is True
    assert "disk full" in str(result.content)
    assert session.saved_memory is False


@pytest.mark.parametrize("text", ["x", "界"])
async def test_save_memory_accepts_single_character_fact(mem_paths, text) -> None:
    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=schemas(registry))
    session = Session()

    result = await dispatch(run, session, _tc("save_memory", {"text": text}), 0)

    assert result.is_error is False
    assert session.saved_memory is True
    assert memory.MEMORY_FILE.read_text(encoding="utf-8") == text + "\n"


@pytest.mark.parametrize("text", ["x", "界"])
async def test_append_log_accepts_single_character_entry(mem_paths, text) -> None:
    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=schemas(registry))

    result = await dispatch(run, Session(), _tc("append_log", {"entry": text}), 0)

    assert result.is_error is False
    assert memory.load_recent_entries(1) == text


@pytest.mark.parametrize(
    "name, field", [("save_memory", "text"), ("append_log", "entry")]
)
@pytest.mark.parametrize("value", [None, True, 1, [], {}, ""])
async def test_persistence_tool_schema_rejects_invalid_text_before_handler(
    mem_paths, name, field, value
) -> None:
    registry = build_registry({})
    run = _mk_run(local_registry=registry, tool_schemas=schemas(registry))

    result = await dispatch(run, Session(), _tc(name, {field: value}), 0)

    assert result.is_error is True
    assert str(result.content).startswith(f"invalid arguments for {name}:")
    assert list(mem_paths.glob("*.md")) == []


# ---------- _handle_create_job ----------


@pytest.mark.asyncio
async def test_create_job_calls_jobs_create_and_marks_session(mocker) -> None:
    spy = mocker.patch("physiclaw.agent.engine.jobs.create_job")
    s = Session()

    out = await _handle_create_job(
        s,
        {
            "id": "user-greet",
            "description": "d",
            "schedule": "0 7 * * *",
            "context": "ten chars at least",
        },
    )

    assert out == "scheduled job 'user-greet'"
    assert s.created_job_ids == {"user-greet"}
    spy.assert_called_once_with(
        id="user-greet",
        description="d",
        schedule="0 7 * * *",
        context="ten chars at least",
        kind="one-time",
    )


@pytest.mark.asyncio
async def test_create_job_uses_explicit_kind_when_provided(mocker) -> None:
    spy = mocker.patch("physiclaw.agent.engine.jobs.create_job")

    await _handle_create_job(
        Session(),
        {
            "id": "x",
            "description": "d",
            "schedule": "* * * * *",
            "context": "ten chars at least",
            "kind": "periodic",
        },
    )

    assert spy.call_args.kwargs["kind"] == "periodic"


# ---------- _handle_get_job ----------


@pytest.mark.asyncio
async def test_get_job_renders_full_job_block(mocker) -> None:
    fake_job = type("J", (), {})()
    fake_job.id = "x"
    fake_job.description = "Say hi"
    fake_job.kind = "periodic"
    fake_job.status = "pend"
    fake_job.schedule = "0 7 * * *"
    fake_job.context = "morning context"
    fake_job.next_fire_time = "2026-04-29T07:00"
    fake_job.last_fire_time = ""
    fake_job.execution_time = ""
    fake_job.execution_result = ""
    mocker.patch("physiclaw.agent.engine.jobs.get_job", return_value=fake_job)

    out = await _handle_get_job(Session(), {"id": "x"})

    assert "## x" in out
    assert "Say hi" in out
    assert "- Schedule: `0 7 * * *`" in out
    # Empty fields render as NEVER ("(never)").
    assert "- Last fire time: (never)" in out


# ---------- _handle_read_memory / _handle_read_logs ----------


@pytest.mark.asyncio
async def test_read_memory_returns_persistent_or_placeholder(mocker) -> None:
    mocker.patch(
        "physiclaw.agent.engine.memory.load_persistent",
        return_value="user prefers metric\nuses AT",
    )

    out = await _handle_read_memory(Session(), {})

    assert out == "user prefers metric\nuses AT"


@pytest.mark.asyncio
async def test_read_memory_placeholder_when_empty(mocker) -> None:
    mocker.patch("physiclaw.agent.engine.memory.load_persistent", return_value="")

    out = await _handle_read_memory(Session(), {})

    assert out == "(memory.md is empty)"


@pytest.mark.asyncio
async def test_read_logs_uses_default_entries_when_omitted(mocker) -> None:
    spy = mocker.patch(
        "physiclaw.agent.engine.memory.load_recent_entries",
        return_value="line",
    )

    await _handle_read_logs(Session(), {})

    # Default = memory.DEFAULT_LOG_ENTRIES (positive int).
    assert spy.call_args.args[0] > 0


@pytest.mark.asyncio
async def test_read_logs_uses_explicit_entries(mocker) -> None:
    spy = mocker.patch(
        "physiclaw.agent.engine.memory.load_recent_entries",
        return_value="entries",
    )

    await _handle_read_logs(Session(), {"entries": 5})

    spy.assert_called_once_with(5)


@pytest.mark.asyncio
async def test_read_logs_placeholder_when_empty(mocker) -> None:
    mocker.patch("physiclaw.agent.engine.memory.load_recent_entries", return_value="")

    out = await _handle_read_logs(Session(), {})

    assert out == "(no log entries found)"


# ---------- _handle_update_memory ----------


@pytest.mark.asyncio
async def test_update_memory_calls_memory_update_fact(mocker) -> None:
    spy = mocker.patch("physiclaw.agent.engine.memory.update_fact")

    out = await _handle_update_memory(Session(), {"old": "metric", "new": "imperial"})

    assert out.startswith("memory.md updated")
    assert "## memory.md (now)" in out  # echoes the full current store
    spy.assert_called_once_with("metric", "imperial")


# ---------- _handle_list_jobs ----------


@pytest.mark.asyncio
async def test_list_jobs_returns_no_jobs_message_when_empty(mocker) -> None:
    mocker.patch("physiclaw.agent.engine.builtin_tool.load_jobs", return_value=[])

    out = await _handle_list_jobs(Session(), {})

    assert out == "no jobs"


@pytest.mark.asyncio
async def test_list_jobs_filters_by_status(mocker) -> None:
    fake = [type("J", (), {})(), type("J", (), {})()]
    fake[0].id, fake[0].kind, fake[0].status = "a", "periodic", "pend"
    fake[1].id, fake[1].kind, fake[1].status = "b", "one-time", "done"
    for j in fake:
        j.description = "d"
        j.next_fire_time = ""

    mocker.patch("physiclaw.agent.engine.builtin_tool.load_jobs", return_value=fake)

    out = await _handle_list_jobs(Session(), {"status": "pend"})

    assert "1 job(s)" in out
    assert " a — " in out  # specific match: id `a` not the letter elsewhere
    assert " b — " not in out


@pytest.mark.asyncio
async def test_list_jobs_no_match_message_when_filter_empty(mocker) -> None:
    fake = [type("J", (), {})()]
    fake[0].id, fake[0].kind, fake[0].status = "a", "periodic", "done"
    fake[0].description = "d"
    fake[0].next_fire_time = ""
    mocker.patch("physiclaw.agent.engine.builtin_tool.load_jobs", return_value=fake)

    out = await _handle_list_jobs(Session(), {"status": "fail"})

    assert out == "no jobs with status='fail'"


@pytest.mark.asyncio
async def test_list_jobs_renders_job_lines(mocker) -> None:
    fake = type("J", (), {})()
    fake.id, fake.kind, fake.status = "x", "periodic", "pend"
    fake.description = "do things"
    fake.next_fire_time = "2026-04-28T07:00"
    mocker.patch("physiclaw.agent.engine.builtin_tool.load_jobs", return_value=[fake])

    out = await _handle_list_jobs(Session(), {})

    assert "[periodic] [pend] x — do things (next: 2026-04-28T07:00)" in out


# ---------- _handle_finish_job ----------


@pytest.mark.asyncio
async def test_finish_job_calls_jobs_finish(mocker) -> None:
    # The handler passes finish_job's reply through verbatim — for a
    # periodic job that reply carries the RE-ARMED warning the agent
    # must see (see jobs.finish_job).
    spy = mocker.patch(
        "physiclaw.agent.engine.jobs.finish_job",
        return_value="finished job 'x' as done",
    )

    out = await _handle_finish_job(
        Session(), {"id": "x", "status": "done", "recap": "ok"}
    )

    assert out == "finished job 'x' as done"
    spy.assert_called_once_with(id="x", status="done", recap="ok")


# ---------- _handle_wait ----------


@pytest.mark.asyncio
async def test_wait_sleeps_for_given_seconds(mocker) -> None:
    sleep = mocker.patch("asyncio.sleep")

    out = await _handle_wait(Session(), {"seconds": 5})

    assert out == "waited 5s — `peek` now to see what changed."
    sleep.assert_awaited_once_with(5)


# ---------- _handle_end_session ----------


@pytest.mark.asyncio
async def test_end_session_marks_status_and_recap() -> None:
    s = Session()

    out = await _handle_end_session(s, {"status": "DONE", "recap": "ok"})

    assert out == "session closing: DONE"
    assert s.sentinel_status == "DONE"
    assert s.sentinel_recap == "ok"


@pytest.mark.asyncio
async def test_end_session_strips_recap() -> None:
    s = Session()

    await _handle_end_session(s, {"status": "DONE", "recap": "  ok  "})

    assert s.sentinel_recap == "ok"


@pytest.mark.asyncio
async def test_end_session_recap_default_empty_string() -> None:
    s = Session()

    await _handle_end_session(s, {"status": "DONE"})

    assert s.sentinel_recap == ""


@pytest.mark.asyncio
async def test_end_session_raises_on_invalid_status() -> None:
    s = Session()

    with pytest.raises(ValueError, match=r"^status must be one of"):
        await _handle_end_session(s, {"status": "MAYBE", "recap": ""})


# ---------- _handle_skill_factory ----------


@pytest.mark.asyncio
async def test_skill_handler_dispatches_via_skill_module(mocker) -> None:
    fake_dispatch = mocker.patch(
        "physiclaw.agent.engine.skill.dispatch", return_value="skill body"
    )
    handler = _handle_skill_factory({})

    out = await handler(Session(), {"name": "wechat"})

    assert out == "skill body"
    fake_dispatch.assert_called_once_with({}, {"name": "wechat"})


async def test_report_screen_layout_handler_delegates(mocker) -> None:
    from physiclaw.agent.engine.builtin_tool import (
        _handle_report_screen_layout,
    )

    rec = mocker.patch(
        "physiclaw.agent.layout.record",
        return_value="LAYOUT SAVED",
    )
    # Not the completing call → no session-ending / restart side effect.
    mocker.patch("physiclaw.agent.layout.is_learned", return_value=False)

    session = Session()
    bbox = [0.03, 0.08, 0.88, 0.13]
    out = await _handle_report_screen_layout(
        session, {"page": "spotlight", "field": "spotlight_input", "bbox": bbox}
    )

    assert out == "LAYOUT SAVED"
    rec.assert_called_once_with("spotlight", "spotlight_input", bbox, None)
    assert session.restart_for_setup is False
    assert session.sentinel_status is None


async def test_report_screen_layout_handler_restarts_on_completion(mocker) -> None:
    from physiclaw.agent.engine.builtin_tool import (
        _handle_report_screen_layout,
    )
    from physiclaw.agent.runtime.sentinel import IDLE

    mocker.patch(
        "physiclaw.agent.layout.record",
        return_value="done",
    )
    # is_learned: False before the call, True after → this call completed setup.
    mocker.patch(
        "physiclaw.agent.layout.is_learned",
        side_effect=[False, True],
    )

    session = Session()
    await _handle_report_screen_layout(
        session,
        {
            "page": "chat-keyboard",
            "app": "wechat",
            "field": "send",
            "bbox": [0.75, 0.87, 0.99, 0.92],
        },
    )

    assert session.restart_for_setup is True
    assert session.sentinel_status == IDLE


async def test_report_screen_layout_handler_no_restart_when_already_complete(
    mocker,
) -> None:
    from physiclaw.agent.engine.builtin_tool import (
        _handle_report_screen_layout,
    )

    mocker.patch("physiclaw.agent.layout.record", return_value="updated")
    # Already complete before AND after → a correction, not a completing call.
    mocker.patch("physiclaw.agent.layout.is_learned", return_value=True)

    session = Session()
    await _handle_report_screen_layout(
        session,
        {
            "page": "chat-keyboard",
            "app": "wechat",
            "field": "send",
            "bbox": [0.76, 0.87, 0.99, 0.92],
        },
    )

    assert session.restart_for_setup is False
    assert session.sentinel_status is None


def test_schemas_flattens_registry_to_wire_dicts() -> None:
    registry = build_registry({})

    out = schemas(registry)

    assert all(set(d) == {"name", "description", "input_schema"} for d in out)
    assert {d["name"] for d in out} >= {
        "note",
        "update_progress",
        "wait",
        "end_session",
    }


def test_build_registry_first_two_tools_are_note_and_update_progress() -> None:
    reg = build_registry({})
    keys = list(reg.keys())

    assert keys[0] == "note"
    assert keys[1] == "update_progress"


def test_build_registry_omits_skill_when_no_skills_discovered() -> None:
    reg = build_registry({})

    assert "Skill" not in reg


def test_build_registry_includes_skill_tool_when_skills_present(
    tmp_path: Path,
) -> None:
    skill_registry = {
        "wechat": Skill(name="wechat", description="d", body="", dir=tmp_path),
    }

    reg = build_registry(skill_registry)

    assert "Skill" in reg
    assert "wechat" in reg["Skill"].description


def test_build_registry_returns_local_tool_instances() -> None:
    reg = build_registry({})

    assert all(isinstance(t, LocalTool) for t in reg.values())


# ---------- run_macro ----------


def _macro_spec(name: str = "demo"):
    from physiclaw.macros.parse import parse_macro

    return parse_macro(
        f"kind: macro\nschema: 1\nname: {name}\ndescription: d\nenabled: true\n"
        "inputs:\n  msg:\n    description: text\n"
        'steps:\n  - send_to_clipboard: "{msg}"\n',
        name,
    )


def test_build_registry_omits_run_macro_when_no_macros() -> None:
    reg = build_registry({}, {})

    assert "run_macro" not in reg


def test_build_registry_includes_run_macro_when_macros_present() -> None:
    reg = build_registry({}, {"demo": _macro_spec()})

    assert "run_macro" in reg
    assert "demo" in reg["run_macro"].description


@pytest.mark.asyncio
async def test_run_macro_handler_unknown_name_raises_with_available() -> None:
    reg = build_registry({}, {"demo": _macro_spec()})

    with pytest.raises(ValueError, match="unknown macro 'nope'.*demo"):
        await reg["run_macro"].handler(Session(), {"name": "nope"})


@pytest.mark.asyncio
async def test_run_macro_handler_runs_and_records_success(mocker) -> None:
    from physiclaw.macros import stats as macro_stats

    class OkMcp:
        async def call_tool(self, name, args=None):
            return [{"type": "text", "text": f"{name} ok | screen: changed"}]

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=OkMcp()),
    )
    reg = build_registry({}, {"demo": _macro_spec()})

    session = Session()
    blocks = await reg["run_macro"].handler(
        session, {"name": "demo", "inputs": {"msg": "hi"}}
    )

    assert isinstance(blocks, list)
    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "text"
    assert "all 1 steps completed" in blocks[0]["text"]
    assert macro_stats.load()["demo"]["total_successes"] == 1
    assert session.failed_macros == set()  # a good run burns nothing


@pytest.mark.asyncio
async def test_run_macro_handler_records_abort(mocker) -> None:
    from physiclaw.macros import stats as macro_stats

    class DownMcp:
        async def call_tool(self, name, args=None):
            raise RuntimeError("arm busy")

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=DownMcp()),
    )
    reg = build_registry({}, {"demo": _macro_spec()})

    session = Session()
    blocks = await reg["run_macro"].handler(
        session, {"name": "demo", "inputs": {"msg": "hi"}}
    )

    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "text"
    assert "ABORTED" in blocks[0]["text"]
    entry = macro_stats.load()["demo"]
    assert entry["total_aborts"] == 1
    assert entry["last_abort"]["reason"] == "tool_error"
    # A failed call may have moved the phone before reporting an error.
    assert session.failed_macros == {"demo"}


@pytest.mark.asyncio
async def test_run_macro_zero_gesture_abort_does_not_burn(mocker) -> None:
    # A failed initial guard leaves the macro eligible for retry.
    from physiclaw.macros.parse import parse_macro

    guarded = parse_macro(
        'kind: macro\nschema: 1\nname: demo\ndescription: d\nsteps:\n  - tap: t\n    at: [0.1, 0.2, 0.3, 0.4]\n    require: "Home"\n',
        "demo",
    )

    class PeekMcp:
        async def call_tool(self, name, args=None):
            return [{"type": "text", "text": "Lock screen"}]

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=PeekMcp()),
    )
    reg = build_registry({}, {"demo": guarded})

    session = Session()
    blocks = await reg["run_macro"].handler(session, {"name": "demo"})

    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "text"
    assert "ABORTED" in blocks[0]["text"]
    assert "before any gesture ran" in blocks[0]["text"]
    assert session.failed_macros == set()


@pytest.mark.asyncio
async def test_run_macro_handler_bad_input_records_and_raises(
    mocker, monkeypatch
) -> None:
    from physiclaw.common import runtime_state
    from physiclaw.common.config import MACRO_FAILURE_ENV_VAR
    from physiclaw.macros import stats as macro_stats
    from physiclaw.macros.model import MacroError

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=object()),
    )
    reg = build_registry({}, {"demo": _macro_spec()})

    monkeypatch.setenv(MACRO_FAILURE_ENV_VAR, "1")
    shutdown = mocker.patch.object(runtime_state, "request_shutdown")
    with pytest.raises(MacroError, match="missing required input"):
        await reg["run_macro"].handler(Session(), {"name": "demo"})

    assert macro_stats.load()["demo"]["last_abort"]["reason"] == "bad_input"
    shutdown.assert_not_called()


class _DownMcp:
    async def call_tool(self, name, args=None):
        raise RuntimeError("arm busy")


@pytest.mark.asyncio
async def test_macro_abort_requests_server_shutdown_when_flagged(
    mocker, monkeypatch, caplog
) -> None:
    from physiclaw.common import runtime_state
    from physiclaw.common.config import MACRO_FAILURE_ENV_VAR

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=_DownMcp()),
    )
    monkeypatch.setenv(MACRO_FAILURE_ENV_VAR, "1")
    shutdown = mocker.patch.object(runtime_state, "request_shutdown", return_value=True)
    reg = build_registry({}, {"demo": _macro_spec()})

    await reg["run_macro"].handler(Session(), {"name": "demo", "inputs": {"msg": "x"}})

    shutdown.assert_called_once_with()
    assert "requesting server shutdown" in caplog.text


@pytest.mark.asyncio
async def test_macro_abort_without_the_flag_never_signals(mocker) -> None:
    from physiclaw.common import runtime_state

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=_DownMcp()),
    )
    shutdown = mocker.patch.object(runtime_state, "request_shutdown")
    reg = build_registry({}, {"demo": _macro_spec()})

    await reg["run_macro"].handler(Session(), {"name": "demo", "inputs": {"msg": "x"}})

    shutdown.assert_not_called()


@pytest.mark.asyncio
async def test_halt_with_no_live_server_degrades_to_the_log(
    mocker, monkeypatch, caplog
) -> None:
    from physiclaw.common import runtime_state
    from physiclaw.common.config import MACRO_FAILURE_ENV_VAR

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=_DownMcp()),
    )
    monkeypatch.setenv(MACRO_FAILURE_ENV_VAR, "1")
    monkeypatch.setattr(runtime_state, "read_live", lambda: None)
    kill = mocker.patch.object(os, "kill")
    reg = build_registry({}, {"demo": _macro_spec()})

    blocks = await reg["run_macro"].handler(
        Session(), {"name": "demo", "inputs": {"msg": "x"}}
    )

    kill.assert_not_called()
    assert "server shutdown request failed" in caplog.text
    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "text"
    assert "ABORTED" in blocks[0]["text"]  # the result still returns normally


@pytest.mark.asyncio
async def test_macro_success_never_consults_the_halt(mocker, monkeypatch) -> None:
    from physiclaw.common import runtime_state
    from physiclaw.common.config import MACRO_FAILURE_ENV_VAR

    class OkMcp:
        async def call_tool(self, name, args=None):
            return [{"type": "text", "text": f"{name} ok | screen: changed"}]

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=OkMcp()),
    )
    monkeypatch.setenv(MACRO_FAILURE_ENV_VAR, "1")
    shutdown = mocker.patch.object(runtime_state, "request_shutdown")
    reg = build_registry({}, {"demo": _macro_spec()})

    await reg["run_macro"].handler(Session(), {"name": "demo", "inputs": {"msg": "x"}})

    shutdown.assert_not_called()


@pytest.mark.asyncio
async def test_add_pitfall_handler_appends_and_sets_flag() -> None:
    from physiclaw.agent.engine import pitfalls

    s = Session()
    out = await _handle_add_pitfall(
        s,
        {
            "items": ["京东: Ai搜索 opens AI chat → use right-side 搜索"],
        },
    )

    assert s.added_pitfalls is True
    assert "1 pitfall" in out
    assert pitfalls.read() == ["京东: Ai搜索 opens AI chat → use right-side 搜索"]


@pytest.mark.asyncio
async def test_add_pitfall_handler_sets_flag_even_when_nothing_added() -> None:
    # An empty add still counts — re-forcing an empty capture is pointless.
    s = Session()
    out = await _handle_add_pitfall(s, {"items": ["   ", ""]})

    assert s.added_pitfalls is True
    assert "0 pitfall" in out


def test_build_registry_includes_all_tool_categories(mocker) -> None:
    mocker.patch("physiclaw.agent.engine.builtin_tool.CONFIG.pitfalls.enabled", True)
    # First run (layout not learned): the setup tool is present.
    mocker.patch("physiclaw.agent.layout.is_learned", return_value=False)
    keys = set(build_registry({}).keys())

    assert keys == {
        "note",
        "update_progress",
        "append_log",
        "save_memory",
        "read_memory",
        "read_logs",
        "update_memory",
        "create_job",
        "get_job",
        "list_jobs",
        "finish_job",
        "wait",
        "report_screen_layout",
        "add_pitfall",
        "end_session",
    }


def test_build_registry_drops_report_screen_layout_once_learned(mocker) -> None:
    mocker.patch("physiclaw.agent.layout.is_learned", return_value=True)
    keys = set(build_registry({}).keys())

    assert "report_screen_layout" not in keys
    assert "note" in keys and "end_session" in keys  # everything else intact


# ---------- run_macro: pack macros (the conductor's hands) ----------


def test_build_registry_registers_run_macro_for_pack_macros_alone() -> None:
    reg = build_registry({}, {}, {"demo/leg": _macro_spec("leg")})

    assert "run_macro" in reg
    # The model-facing description never names pack macros.
    assert "demo/leg" not in reg["run_macro"].description
    assert "none available" in reg["run_macro"].description


@pytest.mark.asyncio
async def test_run_macro_pack_macro_only_runs_for_its_owner(mocker) -> None:
    from physiclaw.macros import stats as macro_stats

    class OkMcp:
        async def call_tool(self, name, args=None):
            return [{"type": "text", "text": f"{name} ok | screen: changed"}]

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=OkMcp()),
    )
    reg = build_registry({}, {}, {"demo/leg": _macro_spec("leg")})

    # A model turn naming the qualified macro gets the same unknown-macro
    # error as any typo — pack macros are uncallable by the model.
    with pytest.raises(ValueError, match="unknown macro 'demo/leg'"):
        await reg["run_macro"].handler(Session(), {"name": "demo/leg"})

    session = Session()
    session.active_plugin = PluginBinding(
        "owner",
        SimpleNamespace(),
        private_macros=frozenset({"demo/leg"}),
        presentation="playbook",
        name="playbook",
    )
    blocks = await reg["run_macro"].handler(
        session, {"name": "demo/leg", "inputs": {"msg": "hi"}}
    )

    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "text"
    assert "all 1 steps completed" in blocks[0]["text"]
    # Stats fold under the qualified name — the pack macro's own decay
    # signal, never shadowing a plain user macro named "leg".
    assert macro_stats.load()["demo/leg"]["total_successes"] == 1
    assert "leg" not in macro_stats.load()


@pytest.mark.asyncio
async def test_run_macro_pack_macro_abort_burns_the_called_name(mocker) -> None:
    class DownMcp:
        async def call_tool(self, name, args=None):
            raise RuntimeError("arm busy")

    mocker.patch(
        "physiclaw.agent.engine.mcp_tool.get_mcp",
        new=mocker.AsyncMock(return_value=DownMcp()),
    )
    reg = build_registry({}, {}, {"demo/leg": _macro_spec("leg")})

    session = Session()
    session.active_plugin = PluginBinding(
        "owner",
        SimpleNamespace(),
        private_macros=frozenset({"demo/leg"}),
        presentation="playbook",
        name="playbook",
    )
    blocks = await reg["run_macro"].handler(
        session, {"name": "demo/leg", "inputs": {"msg": "hi"}}
    )

    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "text"
    assert "ABORTED" in blocks[0]["text"]
    # Burned under the CALLED name, so a healthy user macro named "leg"
    # is never shadowed by the pack macro's failure.
    assert session.failed_macros == {"demo/leg"}


@pytest.mark.asyncio
async def test_plan_progress_reports_only_a_changed_active_step(caplog):
    import logging

    session = Session()
    steps = [{"content": "Find the requested item", "status": "in_progress"}]
    with caplog.at_level(logging.INFO, logger="physiclaw.agent.engine.builtin_tool"):
        await _handle_update_progress(session, {"steps": steps})
        await _handle_update_progress(session, {"steps": steps})
        await _handle_update_progress(
            session, {"understanding": "Find the item for the user"}
        )
        await _handle_update_progress(
            session,
            {"steps": [{"content": "Confirm availability", "status": "in_progress"}]},
        )
    progress = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "task.progress"
    ]
    assert [record.console_message for record in progress] == [
        "Working on: Find the requested item",
        "Working on: Confirm availability",
    ]
    assert all(record.console is True for record in progress)


async def test_plan_shows_upcoming_steps_once_then_only_changed_progress(caplog):
    import logging

    session = Session()
    steps = [
        {"content": "Search for the item", "status": "in_progress"},
        {"content": "Compare options", "status": "pending"},
        {"content": "Report the result", "status": "pending"},
    ]
    with caplog.at_level(logging.INFO, logger="physiclaw.agent.engine.builtin_tool"):
        await _handle_update_progress(session, {"steps": steps})
        await _handle_update_progress(session, {"steps": steps})
        steps = [
            {**steps[0], "status": "completed"},
            {**steps[1], "status": "in_progress"},
            steps[2],
        ]
        await _handle_update_progress(session, {"steps": steps})
    notices = [
        r.console_message for r in caplog.records if getattr(r, "console", False)
    ]
    assert notices == [
        "Plan: 1. Search for the item; 2. Compare options; 3. Report the result",
        "Working on: Compare options",
    ]


async def test_plan_summary_focuses_on_remaining_work_and_bounds_long_plans(caplog):
    import logging

    steps = [{"content": "Already finished", "status": "completed"}] + [
        {"content": f"Upcoming step {i}", "status": "pending"} for i in range(1, 6)
    ]
    with caplog.at_level(logging.INFO, logger="physiclaw.agent.engine.builtin_tool"):
        await _handle_update_progress(Session(), {"steps": steps})
    (record,) = [r for r in caplog.records if getattr(r, "console", False)]
    assert (
        record.console_message
        == "Plan: 2. Upcoming step 1; 3. Upcoming step 2; 4. Upcoming step 3; +2 more"
    )
    assert "Already finished" in record.getMessage()
