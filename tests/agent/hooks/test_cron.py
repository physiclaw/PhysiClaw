"""Tests for `physiclaw.agent.hooks.cron`.

Accepted mutation survivors: 47 presentation-only changes to diagnostic,
prompt and CLI text. Tests assert meaningful timestamps, job ids, stored
results, exit codes and rearming guidance without freezing all prose.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from textwrap import dedent

import pytest
from freezegun import freeze_time

from physiclaw.agent.engine import job_store
from physiclaw.agent.engine import jobs as engine_jobs
from physiclaw.agent.engine.job_store import (
    KIND_ONE_TIME,
    KIND_PERIODIC,
    NEVER,
    STATUS_FIRED,
    STATUS_PEND,
    Job,
)
from physiclaw.agent.hooks import cron
from physiclaw.agent.hooks.cron import (
    _build_trigger_description,
    _cli,
)
from physiclaw.agent.hooks.cron import (
    cron as cron_hook,
)
from physiclaw.common.log_style import FailureState


@pytest.fixture(autouse=True)
def _jobs_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = tmp_path / "jobs.md"
    monkeypatch.setattr(cron, "JOBS_PATH", p)
    monkeypatch.setattr(job_store, "JOBS_PATH", p)
    # The CLI's done/fail/cancel now route through engine.jobs.finish_job,
    # whose module captured its own JOBS_PATH name at import.
    monkeypatch.setattr(engine_jobs, "JOBS_PATH", p)
    for name in ("_load_failure", "_purge_failure", "_expiry_failure", "_save_failure"):
        monkeypatch.setattr(cron, name, FailureState())
    return p


async def test_schedule_outage_does_not_repeat_and_rearms_after_recovery(
    mocker, caplog
):
    import logging

    mocker.patch.object(
        cron,
        "load_jobs",
        side_effect=[
            OSError("offline"),
            OSError("offline"),
            [],
            [],
            OSError("offline"),
        ],
    )
    with caplog.at_level(logging.DEBUG, logger=cron.__name__):
        for _ in range(5):
            assert await cron_hook() is None
    failures = [r for r in caplog.records if "failed to load" in r.getMessage()]
    assert [r.levelno for r in failures] == [
        logging.ERROR,
        logging.DEBUG,
        logging.ERROR,
    ]
    assert all(r.exc_info for r in failures)
    assert sum("available again" in r.getMessage() for r in caplog.records) == 1


def _job_text(
    *,
    job_id: str,
    status: str = STATUS_PEND,
    kind: str = "periodic",
    schedule: str = "0 7 * * *",
    next_fire_time: str = "2026-04-29T07:00",
) -> str:
    return dedent(
        f"""\
        ## {job_id}
        Description text
        - Type: {kind}
        - Status: {status}
        - Schedule: `{schedule}`
        - Context: ten char minimum context
        - Create time: 2026-04-28T07:00
        - Next fire time: {next_fire_time}
        - Last fire time: {NEVER}
        - Execution time: {NEVER}
        - Execution result: {NEVER}
        """
    )


# ---------- _build_trigger_description ----------


def test_build_trigger_description_includes_job_block_and_done_fail_lines() -> None:
    j = Job(
        id="x",
        kind=KIND_PERIODIC,
        schedule="* * * * *",
        description="Do thing",
        context="some context",
    )

    out = _build_trigger_description([j])

    assert "job: x" in out
    assert "description: Do thing" in out
    assert "context: some context" in out
    # Engine tool close instruction — no concrete CLI syntax; each
    # engine path routes through its own jobs surface.
    assert "When you finish each job" in out
    assert "finish_job" in out
    assert "explicit close: x" in out


def test_build_trigger_description_handles_multiple_jobs() -> None:
    a = Job(
        id="a",
        kind=KIND_PERIODIC,
        schedule="* * * * *",
        description="d-a",
        context="ctx",
    )
    b = Job(
        id="b",
        kind=KIND_ONE_TIME,
        schedule="* * * * *",
        description="d-b",
        context="ctx",
    )

    out = _build_trigger_description([a, b])

    assert "job: a" in out
    assert "job: b" in out


# ---------- cron hook ----------


def test_tick_during_cancellation_cannot_claim_the_job(_jobs_path, monkeypatch):
    _jobs_path.write_text(
        _job_text(job_id="due", kind="one-time", next_fire_time="2026-04-28T07:00"),
        encoding="utf-8",
    )

    def cancel_with_overlapping_tick(path, updates):
        # The maintenance CLI has read the pending job and is about to save.
        assert asyncio.run(cron_hook()) is None
        job_store.update_fields(path, updates)

    monkeypatch.setattr(engine_jobs, "update_fields", cancel_with_overlapping_tick)
    with freeze_time("2026-04-28T07:00:00"):
        engine_jobs.finish_job(id="due", status="cancel", recap="Canceled by operator")
        assert asyncio.run(cron_hook()) is None
    assert engine_jobs.get_job("due").status == "cancel"


@pytest.mark.asyncio
async def test_cron_returns_none_when_no_jobs(_jobs_path: Path) -> None:
    assert await cron_hook() is None


@pytest.mark.asyncio
async def test_cron_returns_none_when_load_jobs_raises(
    mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    mocker.patch.object(cron, "load_jobs", side_effect=RuntimeError("boom"))

    with caplog.at_level(logging.ERROR, logger="physiclaw.agent.hooks.cron"):
        out = await cron_hook()

    assert out is None
    assert any("failed to load" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_cron_returns_none_when_no_due_jobs(_jobs_path: Path) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(job_id="future", next_fire_time="2027-01-01T00:00"), encoding="utf-8"
    )

    with freeze_time("2026-04-28T07:00:00"):
        out = await cron_hook()

    assert out is None


@pytest.mark.asyncio
async def test_cron_fires_due_one_time_job_and_marks_fired(
    _jobs_path: Path,
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="due-one",
            kind="one-time",
            schedule="0 7 * * *",
            next_fire_time="2026-04-28T07:00",
        ),
        encoding="utf-8",
    )

    with freeze_time("2026-04-28T07:00:00"):
        trigger = await cron_hook()

    assert trigger is not None
    assert trigger.source == "cron:due-one"
    assert trigger.label == "Description text"
    assert "due-one" in trigger.description
    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: fired" in text
    # One-time job: next fire time set to NEVER after firing.
    assert "- Next fire time: (never)" in text


@pytest.mark.asyncio
async def test_cron_periodic_job_recomputes_next_fire(
    _jobs_path: Path,
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="periodic",
            kind="periodic",
            schedule="0 * * * *",
            next_fire_time="2026-04-28T07:00",
        ),
        encoding="utf-8",
    )

    with freeze_time("2026-04-28T07:00:00"):
        await cron_hook()

    text = _jobs_path.read_text(encoding="utf-8")
    # Periodic schedule "0 * * * *" → next fire is 08:00.
    assert "- Next fire time: 2026-04-28T08:00" in text


@pytest.mark.asyncio
async def test_cron_multiple_due_jobs_combined_in_source(_jobs_path: Path) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="job-a", schedule="0 7 * * *", next_fire_time="2026-04-28T07:00"
        )
        + _job_text(
            job_id="job-b", schedule="0 7 * * *", next_fire_time="2026-04-28T07:00"
        ),
        encoding="utf-8",
    )

    with freeze_time("2026-04-28T07:00:00"):
        trigger = await cron_hook()

    assert trigger is not None
    assert trigger.source == "cron:job-a,job-b"


@pytest.mark.asyncio
async def test_cron_logs_warning_when_purge_stale_raises(
    _jobs_path: Path, mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="x",
            schedule="0 7 * * *",
            next_fire_time="2027-01-01T07:00",
        ),
        encoding="utf-8",
    )
    mocker.patch.object(cron, "purge_stale", side_effect=RuntimeError("nope"))

    with caplog.at_level(logging.ERROR, logger="physiclaw.agent.hooks.cron"):
        await cron_hook()

    assert any("purge_stale failed" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_cron_still_fires_when_update_fields_raises(
    _jobs_path: Path, mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="due",
            schedule="0 7 * * *",
            next_fire_time="2026-04-28T07:00",
        ),
        encoding="utf-8",
    )
    mocker.patch.object(cron, "update_fields", side_effect=OSError("disk full"))

    with caplog.at_level(logging.ERROR, logger="physiclaw.agent.hooks.cron"):
        with freeze_time("2026-04-28T07:00:00"):
            trigger = await cron_hook()

    # Trigger is still produced — better double-fire than miss.
    assert trigger is not None
    assert trigger.source == "cron:due"
    assert any("failed to write fire times" in r.getMessage() for r in caplog.records)


# ---------- CLI ----------


def _run_cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr("sys.argv", ["cron", *args])
    return _cli()


def test_cli_verify_no_file(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    rc = _run_cli(monkeypatch, "verify")

    assert rc == 0
    assert "does not exist yet" in capsys.readouterr().out


def test_cli_default_command_is_verify(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    rc = _run_cli(monkeypatch)

    assert rc == 0
    assert "does not exist yet" in capsys.readouterr().out


def test_cli_verify_lists_jobs(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="alpha",
            schedule="0 7 * * *",
            next_fire_time="2026-04-29T07:00",
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "verify")
    out = capsys.readouterr().out

    assert rc == 0
    assert "1 job(s) parsed" in out
    assert "alpha" in out
    assert "0 7 * * *" in out


def test_cli_verify_parse_error(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text("## bad\n- Type: garbage\n", encoding="utf-8")

    rc = _run_cli(monkeypatch, "verify")

    assert rc == 1
    assert "Cannot parse jobs" in capsys.readouterr().err


def test_cli_jobs_to_do_none(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="x",
            schedule="0 7 * * *",
            next_fire_time="2026-04-29T07:00",
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "jobs-to-do")

    assert rc == 0
    assert "no jobs to do" in capsys.readouterr().out


def test_cli_jobs_to_do_lists_fired(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="firedjob",
            status=STATUS_FIRED,
            schedule="0 7 * * *",
            next_fire_time="2026-04-29T07:00",
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "jobs-to-do")
    out = capsys.readouterr().out

    assert rc == 0
    assert "1 job(s) fired" in out
    assert "firedjob" in out


def test_cli_jobs_to_do_parse_error(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text("## bad\n- Type: garbage\n", encoding="utf-8")

    rc = _run_cli(monkeypatch, "jobs-to-do")

    assert rc == 1
    assert "Cannot parse jobs" in capsys.readouterr().err


def test_cli_done_missing_arg(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    rc = _run_cli(monkeypatch, "done")

    assert rc == 2
    assert "usage:" in capsys.readouterr().out


def test_cli_done_unknown_id(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="real",
            schedule="0 7 * * *",
            next_fire_time="2026-04-29T07:00",
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "done", "nope")

    assert rc == 1
    assert "No job named 'nope'" in capsys.readouterr().err


def test_cli_done_parse_error(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text("## bad\n- Type: garbage\n", encoding="utf-8")

    rc = _run_cli(monkeypatch, "done", "anything")

    assert rc == 1
    assert "Cannot parse jobs" in capsys.readouterr().err


def test_cli_done_one_time_marks_done(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="ot",
            kind="one-time",
            status=STATUS_FIRED,
            schedule="0 7 * * *",
            next_fire_time=NEVER,
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "done", "ot", "all", "good")

    assert rc == 0
    assert "OK: done ot" in capsys.readouterr().out
    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: done" in text
    assert "- Execution result: all good" in text


def test_cli_fail_one_time_marks_fail(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="ot",
            kind="one-time",
            status=STATUS_FIRED,
            schedule="0 7 * * *",
            next_fire_time=NEVER,
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "fail", "ot")

    assert rc == 0
    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: fail" in text
    assert "- Execution result: fail" in text


def test_cli_done_periodic_resets_to_pend(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="p",
            kind="periodic",
            status=STATUS_FIRED,
            schedule="0 * * * *",
            next_fire_time="2026-04-28T08:00",
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "done", "p", "ok")

    assert rc == 0
    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: pend" in text
    # The CLI wraps finish_job, so a periodic close must surface the
    # same re-arm warning finish_job's callers get — agents read "done"
    # as "over" while the job re-arms and fires again minutes later.
    out = capsys.readouterr().out
    assert "PERIODIC" in out
    assert "2026-04-28T08:00" in out
    assert "cancel p" in out


def test_cli_done_one_time_prints_no_rearm_note(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="o",
            kind="one-time",
            status=STATUS_FIRED,
            schedule="0 7 28 4 *",
            next_fire_time=NEVER,
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "done", "o", "ok")

    assert rc == 0
    assert "PERIODIC" not in capsys.readouterr().out


def test_cli_cancel_marks_cancel(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="c",
            schedule="0 7 * * *",
            next_fire_time="2026-04-29T07:00",
        ),
        encoding="utf-8",
    )

    rc = _run_cli(monkeypatch, "cancel", "c")

    assert rc == 0
    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: cancel" in text


def test_cli_done_write_error(
    _jobs_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    capsys: pytest.CaptureFixture,
) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text(
        _job_text(
            job_id="x",
            kind="one-time",
            status=STATUS_FIRED,
            schedule="0 7 * * *",
            next_fire_time=NEVER,
        ),
        encoding="utf-8",
    )
    # The CLI's mutation now lives in engine.jobs.finish_job — patch the
    # update_fields IT calls, not the hook's own (used only for fire times).
    mocker.patch.object(engine_jobs, "update_fields", side_effect=OSError("boom"))

    rc = _run_cli(monkeypatch, "done", "x")

    assert rc == 1
    assert "Cannot save jobs" in capsys.readouterr().err


def test_cli_purge_nothing(
    _jobs_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    capsys: pytest.CaptureFixture,
) -> None:
    mocker.patch.object(cron, "purge_stale", return_value=[])

    rc = _run_cli(monkeypatch, "purge")

    assert rc == 0
    assert "nothing to purge" in capsys.readouterr().out


def test_cli_purge_with_results(
    _jobs_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    capsys: pytest.CaptureFixture,
) -> None:
    mocker.patch.object(cron, "purge_stale", return_value=["a", "b"])

    rc = _run_cli(monkeypatch, "purge")
    out = capsys.readouterr().out

    assert rc == 0
    assert "purged 2 stale job(s)" in out
    assert "a, b" in out


def test_cli_unknown_command_returns_2(
    _jobs_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    rc = _run_cli(monkeypatch, "unknownsubcmd")

    assert rc == 2
    assert "usage:" in capsys.readouterr().out


def _run_module(monkeypatch, *args):
    import runpy
    import sys

    from physiclaw.agent.runtime import hook

    # Exercise the module entry point without leaving its decorator registered.
    with monkeypatch.context() as patcher:
        patcher.setattr(hook, "_hooks", [])
        patcher.setattr(sys, "argv", ["cron", *args])
        with pytest.raises(SystemExit) as stopped:
            runpy.run_path(cron.__file__, run_name="__main__")
    return stopped.value.code


def test_regression_purge_reports_malformed_jobs_without_a_traceback(
    _jobs_path, monkeypatch, capsys
):
    _jobs_path.write_text("## invalid\n- Type: unknown\n", encoding="utf-8")
    before = _jobs_path.read_bytes()

    status = _run_module(monkeypatch, "purge")

    assert status == 1
    assert "Cannot parse jobs" in capsys.readouterr().err
    assert _jobs_path.read_bytes() == before


def test_regression_purge_reports_io_failure_without_a_traceback(
    _jobs_path, monkeypatch, mocker, capsys
):
    _jobs_path.write_text(
        _job_text(job_id="closed", kind="one-time", status="done"), encoding="utf-8"
    )
    before = _jobs_path.read_bytes()
    mocker.patch.object(
        job_store, "write_text_atomic", side_effect=OSError("disk full")
    )

    status = _run_module(monkeypatch, "purge")

    assert status == 1
    assert "Cannot save jobs: disk full" in capsys.readouterr().err
    assert _jobs_path.read_bytes() == before


def test_closing_an_already_terminal_job_reports_error_without_mutating_it(
    _jobs_path, monkeypatch, capsys
):
    _jobs_path.write_text(
        _job_text(job_id="closed", kind="one-time", status="done"), encoding="utf-8"
    )
    before = _jobs_path.read_bytes()

    status = _run_module(monkeypatch, "done", "closed", "again")

    assert status == 1
    assert "already in terminal status" in capsys.readouterr().err
    assert _jobs_path.read_bytes() == before


@pytest.mark.asyncio
async def test_expiration_failure_does_not_starve_an_independent_due_job(
    _jobs_path, mocker, caplog
):
    _jobs_path.write_text(
        _job_text(job_id="due", next_fire_time="2026-04-28T07:00"), encoding="utf-8"
    )
    mocker.patch.object(
        cron, "expire_stale_fired", side_effect=OSError("expire denied")
    )

    with freeze_time("2026-04-28T07:00:00"):
        trigger = await cron_hook()

    assert trigger is not None and trigger.source == "cron:due"
    assert "- Status: fired" in _jobs_path.read_text(encoding="utf-8")
    assert "expire_stale_fired failed" in caplog.text


@pytest.mark.asyncio
async def test_stale_periodic_job_is_rearmed_then_fired_once(_jobs_path):
    _jobs_path.write_text(
        _job_text(
            job_id="stale", status="fired", next_fire_time="2026-04-28T07:00"
        ).replace("- Last fire time: (never)", "- Last fire time: 2026-04-27T07:00"),
        encoding="utf-8",
    )

    with freeze_time("2026-04-29T07:00:00"):
        first = await cron_hook()
        second = await cron_hook()
        third = await cron_hook()

    assert first is None and third is None
    assert second is not None and second.source == "cron:stale"
    assert "- Next fire time: 2026-04-30T07:00" in _jobs_path.read_text(
        encoding="utf-8"
    )


@pytest.mark.asyncio
async def test_missing_next_occurrence_does_not_mark_a_due_job_fired(
    _jobs_path, mocker
):
    _jobs_path.write_text(
        _job_text(job_id="due", next_fire_time="2026-04-28T07:00"), encoding="utf-8"
    )
    before = _jobs_path.read_bytes()
    mocker.patch.object(cron, "next_fire", return_value=None)

    with freeze_time("2026-04-28T07:00:00"):
        with pytest.raises(RuntimeError, match="no next fire for due"):
            await cron_hook()

    assert _jobs_path.read_bytes() == before


@pytest.mark.asyncio
async def test_cron_registers_and_dispatches_due_jobs(fresh_hook_module, _jobs_path):
    from physiclaw.agent.runtime.hook import check_hooks

    _jobs_path.write_text(
        _job_text(job_id="due", next_fire_time="2026-04-28T07:00"), encoding="utf-8"
    )
    fresh_hook_module(cron, "cron")

    with freeze_time("2026-04-28T07:00:00"):
        triggers = await check_hooks()

    assert len(triggers) == 1 and triggers[0].source == "cron:due"
    assert "- Status: fired" in _jobs_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("command", ["done", "fail"])
def test_periodic_close_preserves_one_word_recap_and_explains_rearming(
    command, _jobs_path, monkeypatch, capsys
):
    _jobs_path.write_text(
        _job_text(job_id="periodic", status="fired"), encoding="utf-8"
    )

    status = _run_module(monkeypatch, command, "periodic", "completed")

    assert status == 0
    assert "- Execution result: completed" in _jobs_path.read_text(encoding="utf-8")
    output = capsys.readouterr().out
    assert "PERIODIC" in output and "2026-04-29T07:00" in output


def test_verify_reports_saved_times_and_result(_jobs_path, monkeypatch, capsys):
    _jobs_path.write_text(
        _job_text(job_id="reported", status="fired")
        .replace("- Last fire time: (never)", "- Last fire time: 2026-04-28T07:00")
        .replace("- Execution time: (never)", "- Execution time: 2026-04-28T07:05")
        .replace("- Execution result: (never)", "- Execution result: prior result"),
        encoding="utf-8",
    )

    status = _run_module(monkeypatch, "verify")

    assert status == 0
    output = capsys.readouterr().out
    assert "next: 2026-04-29T07:00" in output
    assert "last: 2026-04-28T07:00" in output
    assert "exec: 2026-04-28T07:05" in output
    assert "result: prior result" in output
