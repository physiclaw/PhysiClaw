"""Tests for `physiclaw.agent.engine.jobs` — engine-side job ops.

The module-level `JOBS_PATH` (imported from job_store) is captured at
session import. The autouse `_jobs_path` fixture re-points it on BOTH
modules so file I/O lands in tmp_path.

`freezegun` is used wherever the function reads `dt.datetime.now()`
internally (create_job, upsert_auto_wait_check, finish_job).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from textwrap import dedent

import pytest
from freezegun import freeze_time

from physiclaw.agent.engine import job_store, jobs
from physiclaw.agent.engine.job_store import (
    KIND_PERIODIC,
    NEVER,
    STATUS_CANCEL,
    STATUS_DONE,
    STATUS_FAIL,
)
from physiclaw.agent.runtime.hook import Trigger


@pytest.fixture(autouse=True)
def _jobs_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Per-test jobs.md location."""
    p = tmp_path / "jobs.md"
    monkeypatch.setattr(jobs, "JOBS_PATH", p)
    monkeypatch.setattr(job_store, "JOBS_PATH", p)
    return p


def _job_text(
    *,
    job_id: str = "user-greet-2026-04-28",
    description: str = "Say hi to user",
    kind: str = "periodic",
    status: str = "pend",
    schedule: str = "0 7 * * *",
    context: str = "ten char minimum context",
    create_time: str = "2026-04-28T07:00",
    next_fire_time: str = "2026-04-29T07:00",
    last_fire_time: str = NEVER,
    execution_time: str = NEVER,
    execution_result: str = NEVER,
) -> str:
    return dedent(
        f"""\
        ## {job_id}
        {description}
        - Type: {kind}
        - Status: {status}
        - Schedule: `{schedule}`
        - Context: {context}
        - Create time: {create_time}
        - Next fire time: {next_fire_time}
        - Last fire time: {last_fire_time}
        - Execution time: {execution_time}
        - Execution result: {execution_result}
        """
    )


def _write_jobs(_jobs_path: Path, *sections: str) -> None:
    _jobs_path.parent.mkdir(parents=True, exist_ok=True)
    _jobs_path.write_text("\n".join(sections), encoding="utf-8")


# ---------- fired_job_ids ----------


def test_fired_job_ids_extracts_single_id_from_cron_source() -> None:
    triggers = [Trigger(description="x", source="cron:user-greet")]

    assert jobs.fired_job_ids(triggers) == ["user-greet"]


def test_fired_job_ids_splits_comma_separated_ids() -> None:
    triggers = [Trigger(description="x", source="cron:a,b,c")]

    assert jobs.fired_job_ids(triggers) == ["a", "b", "c"]


def test_fired_job_ids_skips_non_cron_sources() -> None:
    triggers = [
        Trigger(description="x", source="phone"),
        Trigger(description="y", source="cron:job-a"),
        Trigger(description="z", source=""),
    ]

    assert jobs.fired_job_ids(triggers) == ["job-a"]


def test_fired_job_ids_skips_empty_segments_in_split() -> None:
    triggers = [Trigger(description="x", source="cron:a,,b,")]

    assert jobs.fired_job_ids(triggers) == ["a", "b"]


def test_fired_job_ids_returns_empty_for_no_triggers() -> None:
    assert jobs.fired_job_ids([]) == []


# ---------- format_fired ----------


def test_format_fired_returns_empty_when_no_cron_triggers() -> None:
    assert jobs.format_fired([Trigger(description="x", source="phone")]) == ""


def test_format_fired_returns_empty_when_load_jobs_raises(
    _jobs_path: Path, mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    mocker.patch.object(jobs, "load_jobs", side_effect=RuntimeError("boom"))

    with caplog.at_level(logging.ERROR, logger="physiclaw.agent.engine.jobs"):
        out = jobs.format_fired([Trigger(description="x", source="cron:job-a")])

    assert out == ""
    assert any("failed to load jobs.md" in r.getMessage() for r in caplog.records)


def test_format_fired_returns_empty_when_no_matching_jobs(
    _jobs_path: Path,
) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="other-job"))

    out = jobs.format_fired([Trigger(description="x", source="cron:not-found")])

    assert out == ""


def test_format_fired_renders_block_per_fired_job(_jobs_path: Path) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="user-greet",
            description="Say hi",
            context="morning greeting context",
        ),
    )

    out = jobs.format_fired([Trigger(description="x", source="cron:user-greet")])

    assert out == (
        "## Scheduled jobs firing now\n\n"
        "### user-greet\n"
        "Say hi\n\n"
        "Context: morning greeting context"
    )


# ---------- create_job: validation ----------


def test_create_job_invalid_id_raises() -> None:
    with pytest.raises(
        ValueError, match=r"^invalid job id 'BadId' \(lowercase \+ digits \+ hyphens\)$"
    ):
        jobs.create_job(
            id="BadId",
            description="d",
            schedule="* * * * *",
            context="ten char minimum context",
        )


def test_create_job_invalid_kind_raises() -> None:
    with pytest.raises(
        ValueError, match=r"^kind must be one-time or periodic, got 'hourly'$"
    ):
        jobs.create_job(
            id="x",
            description="d",
            schedule="* * * * *",
            context="ten char minimum context",
            kind="hourly",
        )


def test_create_job_invalid_schedule_raises() -> None:
    with pytest.raises(ValueError, match=r"^invalid cron expression"):
        jobs.create_job(
            id="x",
            description="d",
            schedule="not cron",
            context="ten char minimum context",
        )


@pytest.mark.parametrize("job_id", ["x\n", "x\r\n", "x\u2028", " x", "x "])
def test_regression_create_job_rejects_ids_that_change_on_reload(
    _jobs_path: Path, job_id: str
) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="x"))
    before = _jobs_path.read_bytes()

    with pytest.raises(ValueError, match="invalid job id"):
        jobs.create_job(
            id=job_id,
            description="Reject a noncanonical id",
            schedule="0 9 * * *",
            context="Keep the existing job readable",
        )

    assert _jobs_path.read_bytes() == before
    assert [job.id for job in job_store.load_jobs()] == ["x"]


@pytest.mark.parametrize(
    "schedule",
    ["* * * * * 30", "0 9 * * * 0 2027", "R 9 * * *", "0 9 * * r", "r(0-15) 9 * * *"],
)
def test_regression_create_job_rejects_unsupported_cron_before_writing(
    _jobs_path: Path, schedule: str
) -> None:
    with pytest.raises(ValueError, match="invalid cron expression"):
        jobs.create_job(
            id="unsupported",
            description="Reject schedules that cannot round trip",
            schedule=schedule,
            context="Use deterministic minute-based schedules",
        )

    assert not _jobs_path.exists()


@pytest.mark.parametrize("schedule", ["@daily", "@hourly", "0 7 * MAR THU"])
def test_create_job_preserves_deterministic_aliases_and_named_fields(
    _jobs_path: Path, schedule: str
) -> None:
    with freeze_time("2026-04-28T14:30:00"):
        jobs.create_job(
            id="compatible",
            description="Keep supported cron syntax",
            schedule=schedule,
            context="Existing deterministic schedules stay readable",
        )

    loaded = job_store.load_jobs()

    assert len(loaded) == 1
    assert loaded[0].schedule == schedule
    assert job_store.matches_now(
        schedule, dt.datetime.fromisoformat(loaded[0].next_fire_time)
    )


def test_create_job_short_context_raises() -> None:
    with pytest.raises(ValueError, match=r"^context must be at least 10 characters$"):
        jobs.create_job(
            id="x",
            description="d",
            schedule="* * * * *",
            context="short",
        )


def test_create_job_empty_description_raises() -> None:
    with pytest.raises(ValueError, match=r"^description is required$"):
        jobs.create_job(
            id="x",
            description="   ",
            schedule="* * * * *",
            context="ten char minimum context",
        )


def test_create_job_duplicate_id_raises(_jobs_path: Path) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="dup-id"))

    with pytest.raises(ValueError, match=r"^job id already exists: 'dup-id'$"):
        jobs.create_job(
            id="dup-id",
            description="d",
            schedule="* * * * *",
            context="ten char minimum context",
        )


def test_create_job_terminal_duplicate_id_still_raises(_jobs_path: Path) -> None:
    # Even a terminal entry blocks the id — the agent must pick fresh.
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="closed-id",
            status="done",
            next_fire_time=NEVER,
            execution_time="2026-04-28T07:30",
            last_fire_time="2026-04-28T07:00",
        ),
    )

    with pytest.raises(ValueError, match=r"already exists"):
        jobs.create_job(
            id="closed-id",
            description="d",
            schedule="* * * * *",
            context="ten char minimum context",
        )


# ---------- create_job: happy path ----------


def test_create_job_writes_block_with_jobs_header_when_file_missing(
    _jobs_path: Path,
) -> None:
    with freeze_time("2026-04-28T07:00:00"):
        jobs.create_job(
            id="user-greet",
            description="Say hi",
            schedule="0 7 * * *",
            context="morning greeting context",
        )

    text = _jobs_path.read_text(encoding="utf-8")
    assert text.startswith("# Jobs\n")
    assert "## user-greet" in text
    assert "- Type: one-time" in text  # default kind
    assert "- Schedule: `0 7 * * *`" in text


def test_create_job_appends_block_when_file_already_exists(
    _jobs_path: Path,
) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="existing"))

    with freeze_time("2026-04-28T07:00:00"):
        jobs.create_job(
            id="new-job",
            description="Hi",
            schedule="0 8 * * *",
            context="another context here",
        )

    text = _jobs_path.read_text(encoding="utf-8")
    # "# Jobs" header NOT re-added on append.
    assert text.count("# Jobs") == 0
    assert "## existing" in text
    assert "## new-job" in text


def test_create_job_records_create_time_from_now(_jobs_path: Path) -> None:
    with freeze_time("2026-04-28T14:30:00"):
        jobs.create_job(
            id="x",
            description="d",
            schedule="0 * * * *",
            context="ten chars at least",
        )

    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Create time: 2026-04-28T14:30" in text


def test_create_job_records_next_fire_from_cron_schedule(
    _jobs_path: Path,
    caplog,
) -> None:
    import logging

    with caplog.at_level(logging.INFO), freeze_time("2026-04-28T14:30:00"):
        jobs.create_job(
            id="x",
            description="d",
            schedule="0 * * * *",  # next minute :00
            context="ten chars at least",
        )

    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Next fire time: 2026-04-28T15:00" in text
    record = next(
        r for r in caplog.records if getattr(r, "event", "") == "task.scheduled"
    )
    assert record.console is True
    assert "next 2026-04-28T15:00" in record.console_message


def test_create_job_periodic_rejects_high_frequency_schedule(
    _jobs_path: Path,
) -> None:
    # A */5 periodic "reply watcher" loops forever at full-agent cost
    # (done re-arms it) — refused with a pointer to one-time.
    with (
        freeze_time("2026-04-28T07:00:00"),
        pytest.raises(ValueError, match="ONE-TIME"),
    ):
        jobs.create_job(
            id="watcher",
            description="d",
            schedule="*/5 * * * *",
            context="ten chars at least",
            kind=KIND_PERIODIC,
        )

    assert not _jobs_path.exists()


def test_create_job_one_time_allows_high_frequency_schedule(
    _jobs_path: Path,
) -> None:
    # The floor is periodic-only — a one-time job fires once no matter
    # what period its cron expression implies.
    with freeze_time("2026-04-28T07:00:00"):
        jobs.create_job(
            id="check-once",
            description="d",
            schedule="*/5 * * * *",
            context="ten chars at least",
        )

    assert "- Type: one-time" in _jobs_path.read_text(encoding="utf-8")


def test_min_fire_gap_uses_smallest_gap_of_mixed_schedule() -> None:
    # `0,10 9 * * *` alternates 10 min and ~24 h gaps — the 10 min
    # burst is what the floor must catch.
    gap = job_store.min_fire_gap("0,10 9 * * *", dt.datetime(2026, 4, 28, 7, 0))
    assert gap == dt.timedelta(minutes=10)


@pytest.mark.parametrize("start_hour", [0, 5, 10, 13, 23])
def test_periodic_schedule_checks_short_gaps_late_in_the_daily_cycle(
    _jobs_path, start_hour
):
    with (
        freeze_time(dt.datetime(2026, 10, 25, start_hour)),
        pytest.raises(ValueError, match="every 20 min"),
    ):
        jobs.create_job(
            id="bursty-job",
            description="mixed schedule",
            schedule="0,40 0,2,4,6,8,10,11 * * *",
            context="ten chars at least",
            kind=KIND_PERIODIC,
        )

    assert not _jobs_path.exists()


def test_min_fire_gap_does_not_invent_midnight_fires_on_unscheduled_days():
    gap = job_store.min_fire_gap("0,40 0,23 * * 1", dt.datetime(2026, 10, 25))
    assert gap == dt.timedelta(minutes=40)


def test_create_job_periodic_kind_records_periodic(_jobs_path: Path) -> None:
    with freeze_time("2026-04-28T07:00:00"):
        jobs.create_job(
            id="repeat-job",
            description="d",
            schedule="0 7 * * *",
            context="ten chars at least",
            kind=KIND_PERIODIC,
        )

    assert "- Type: periodic" in _jobs_path.read_text(encoding="utf-8")


# ---------- upsert_auto_wait_check ----------


@pytest.mark.parametrize("job_id", [jobs.AUTO_WAIT_JOB_ID, "wait-check-auto-1"])
def test_create_job_rejects_reserved_wait_ids(_jobs_path, job_id):
    with pytest.raises(ValueError, match="reserved"):
        jobs.create_job(
            id=job_id,
            description="Custom task",
            context="Remember to check the reply",
            schedule="0 7 * * *",
        )
    assert not _jobs_path.exists()


@pytest.mark.parametrize("kind", ["periodic", "one-time"])
@pytest.mark.parametrize("status", ["pend", "cancel"])
@freeze_time("2026-04-28T14:00:00")
def test_auto_wait_preserves_unrelated_jobs_with_reserved_ids(_jobs_path, kind, status):
    _write_jobs(
        _jobs_path,
        _job_text(job_id=jobs.AUTO_WAIT_JOB_ID, kind=kind, status=status),
        _job_text(job_id="wait-check-auto-1", status="cancel"),
    )
    original = job_store.load_jobs()

    jobs.upsert_auto_wait_check(dt.datetime(2026, 4, 28, 14, 30))
    jobs.upsert_auto_wait_check(dt.datetime(2026, 4, 28, 14, 45))

    *custom, followup = job_store.load_jobs()
    assert custom == original
    assert followup.id == "wait-check-auto-2"
    assert followup.kind == "one-time"
    assert followup.status == "pend"
    assert followup.next_fire_time == "2026-04-28T14:45"
    assert followup.description == jobs._AUTO_WAIT_DESCRIPTION
    assert followup.context == jobs._AUTO_WAIT_CONTEXT


@freeze_time("2026-04-28T14:00:00")
def test_auto_wait_reuses_fallback_after_collision_is_purged(_jobs_path):
    _write_jobs(_jobs_path, _job_text(job_id=jobs.AUTO_WAIT_JOB_ID, status="cancel"))
    jobs.upsert_auto_wait_check(dt.datetime(2026, 4, 28, 14, 30))
    job_store.purge_stale()

    jobs.upsert_auto_wait_check(dt.datetime(2026, 4, 28, 14, 45))

    [followup] = job_store.load_jobs()
    assert followup.id == "wait-check-auto-1"
    assert followup.next_fire_time == "2026-04-28T14:45"


def test_upsert_auto_wait_creates_when_absent(_jobs_path: Path, caplog) -> None:
    import logging

    from physiclaw.common.log_style import ConsoleFilter

    target = dt.datetime(2026, 4, 28, 14, 30)

    with caplog.at_level(logging.INFO), freeze_time("2026-04-28T14:00:00"):
        jobs.upsert_auto_wait_check(target)

    # The session-outcome contract owns the one user-facing follow-up notice.
    assert not [r for r in caplog.records if ConsoleFilter(verbose=False).filter(r)]

    text = _jobs_path.read_text(encoding="utf-8")
    assert f"## {jobs.AUTO_WAIT_JOB_ID}" in text
    assert "- Schedule: `30 14 28 4 *`" in text
    assert "- Next fire time: 2026-04-28T14:30" in text


def test_upsert_auto_wait_updates_existing_to_pend_with_new_schedule(
    _jobs_path: Path,
) -> None:
    # Pre-populate a stale auto-wait entry in done state.
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id=jobs.AUTO_WAIT_JOB_ID,
            kind="one-time",
            description=jobs._AUTO_WAIT_DESCRIPTION,
            context=jobs._AUTO_WAIT_CONTEXT,
            status="done",
            schedule="0 0 1 1 *",
            next_fire_time=NEVER,
            last_fire_time="2026-04-27T12:00",
            execution_time="2026-04-27T12:30",
            execution_result="prior run",
        ),
    )
    target = dt.datetime(2026, 4, 28, 14, 30)

    with freeze_time("2026-04-28T14:00:00"):
        jobs.upsert_auto_wait_check(target)

    [followup] = job_store.load_jobs()
    assert followup.id == jobs.AUTO_WAIT_JOB_ID
    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: pend" in text
    assert "- Schedule: `30 14 28 4 *`" in text
    assert "- Next fire time: 2026-04-28T14:30" in text
    assert "- Last fire time: (never)" in text
    assert "- Execution time: (never)" in text
    assert "- Execution result: (never)" in text


# ---------- get_job ----------


def test_get_job_returns_full_job_for_known_id(_jobs_path: Path) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="found"))

    j = jobs.get_job("found")

    assert j.id == "found"
    assert j.description == "Say hi to user"


def test_get_job_raises_for_unknown_id(_jobs_path: Path) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="other"))

    with pytest.raises(ValueError, match=r"^no job with id 'missing'$"):
        jobs.get_job("missing")


# ---------- finish_job ----------


@pytest.mark.parametrize("bad_status", ["pend", "fired", "running", "started"])
def test_finish_job_invalid_status_raises(_jobs_path: Path, bad_status: str) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="x", status="fired"))

    with pytest.raises(
        ValueError,
        match=r"^status must be one of \['cancel', 'done', 'fail'\], got",
    ):
        jobs.finish_job(id="x", status=bad_status, recap="r")


def test_finish_job_unknown_id_raises(_jobs_path: Path) -> None:
    _write_jobs(_jobs_path, _job_text(job_id="other", status="fired"))

    with pytest.raises(ValueError, match=r"^no job with id 'missing'$"):
        jobs.finish_job(id="missing", status=STATUS_DONE, recap="r")


def test_regression_finish_job_invalid_unicode_preserves_all_jobs(
    _jobs_path: Path,
) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(job_id="fired", kind="one-time", status="fired"),
        _job_text(job_id="pending"),
    )
    before = _jobs_path.read_bytes()

    with pytest.raises(UnicodeEncodeError):
        jobs.finish_job(id="fired", status=STATUS_DONE, recap="invalid \ud800")

    assert _jobs_path.read_bytes() == before
    assert [(job.id, job.status) for job in job_store.load_jobs()] == [
        ("fired", "fired"),
        ("pending", "pend"),
    ]


def test_finish_job_already_terminal_raises(_jobs_path: Path) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="closed",
            status="done",
            next_fire_time=NEVER,
            execution_time="2026-04-28T07:30",
            last_fire_time="2026-04-28T07:00",
        ),
    )

    with pytest.raises(
        ValueError, match=r"^job 'closed' is already in terminal status 'done'$"
    ):
        jobs.finish_job(id="closed", status=STATUS_DONE, recap="r")


def test_finish_job_one_time_done_marks_done(_jobs_path: Path) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="one-time",
            kind="one-time",
            status="fired",
        ),
    )

    with freeze_time("2026-04-28T08:00:00"):
        jobs.finish_job(id="one-time", status=STATUS_DONE, recap="all good")

    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: done" in text
    assert "- Execution time: 2026-04-28T08:00" in text
    assert "- Execution result: all good" in text


def test_finish_job_periodic_done_resets_to_pend(_jobs_path: Path) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="periodic",
            kind="periodic",
            status="fired",
        ),
    )

    with freeze_time("2026-04-28T08:00:00"):
        jobs.finish_job(id="periodic", status=STATUS_DONE, recap="ok")

    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: pend" in text


def test_finish_job_periodic_done_reply_flags_rearm(_jobs_path: Path, caplog) -> None:
    # The re-fire trap: an agent reads "done" as "over" while the
    # periodic job re-arms and fires again minutes later. The tool
    # reply must state the re-arm and the permanent way out (cancel).
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="periodic",
            kind="periodic",
            status="fired",
            next_fire_time="2026-04-29T07:00",
        ),
    )

    import logging

    with caplog.at_level(logging.INFO), freeze_time("2026-04-28T08:00:00"):
        out = jobs.finish_job(id="periodic", status=STATUS_DONE, recap="ok")

    assert "RE-ARMED" in out
    assert "2026-04-29T07:00" in out
    assert "cancel" in out
    record = next(
        r for r in caplog.records if getattr(r, "event", "") == "task.schedule_updated"
    )
    assert record.console is True
    assert "Say hi to user" in record.console_message
    assert "next 2026-04-29T07:00" in record.console_message


def test_finish_job_one_time_reply_is_plain(_jobs_path: Path) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="one-shot",
            kind="one-time",
            status="fired",
        ),
    )

    with freeze_time("2026-04-28T08:00:00"):
        out = jobs.finish_job(id="one-shot", status=STATUS_DONE, recap="ok")

    assert out == "finished job 'one-shot' as done"


def test_finish_job_periodic_fail_also_resets_to_pend(_jobs_path: Path) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="periodic",
            kind="periodic",
            status="fired",
        ),
    )

    with freeze_time("2026-04-28T08:00:00"):
        jobs.finish_job(id="periodic", status=STATUS_FAIL, recap="boom")

    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: pend" in text


def test_finish_job_periodic_cancel_stays_canceled(_jobs_path: Path) -> None:
    # cancel is permanent even on periodic jobs.
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="periodic",
            kind="periodic",
            status="fired",
        ),
    )

    with freeze_time("2026-04-28T08:00:00"):
        jobs.finish_job(id="periodic", status=STATUS_CANCEL, recap="stop")

    text = _jobs_path.read_text(encoding="utf-8")
    assert "- Status: cancel" in text


def test_finish_job_uses_status_as_recap_when_recap_blank(
    _jobs_path: Path,
) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(
            job_id="x",
            kind="one-time",
            status="fired",
        ),
    )

    with freeze_time("2026-04-28T08:00:00"):
        jobs.finish_job(id="x", status=STATUS_DONE, recap="   ")

    text = _jobs_path.read_text(encoding="utf-8")
    # Empty recap → status name as recap.
    assert "- Execution result: done" in text


# ---------- newline sanitation (writers must never corrupt jobs.md) ----------


def test_create_job_folds_multiline_context_and_file_still_parses(
    _jobs_path: Path,
) -> None:
    with freeze_time("2026-07-16T09:00:00"):
        jobs.create_job(
            id="user-batteries-2026-07-16",
            description="Resume the battery order",
            schedule="30 9 17 7 *",
            context="User asked for AA batteries.\nCart already has 2 items.",
        )

    loaded = job_store.load_jobs()
    assert len(loaded) == 1
    assert loaded[0].context == "User asked for AA batteries. Cart already has 2 items."


def test_create_job_folds_multiline_description(_jobs_path: Path) -> None:
    with freeze_time("2026-07-16T09:00:00"):
        jobs.create_job(
            id="user-desc-2026-07-16",
            description="Check the order\r\nand report back",
            schedule="30 9 17 7 *",
            context="Waiting on shipment confirmation.",
        )

    assert job_store.load_jobs()[0].description == "Check the order and report back"


def test_create_job_folds_schedule_with_trailing_newline(_jobs_path: Path) -> None:
    # croniter.is_valid tolerates the newline; the file must not carry it.
    with freeze_time("2026-07-16T09:00:00"):
        jobs.create_job(
            id="user-sched-2026-07-16",
            description="Check back",
            schedule="30 9 17 7 *\n",
            context="Waiting on shipment confirmation.",
        )

    assert job_store.load_jobs()[0].schedule == "30 9 17 7 *"


def test_create_job_rejects_field_lookalike_description(_jobs_path: Path) -> None:
    # A '- Status: x' description would silently BECOME the Status field.
    with pytest.raises(ValueError, match="Field"):
        jobs.create_job(
            id="user-bad-2026-07-16",
            description="- Status: keep checking",
            schedule="30 9 17 7 *",
            context="Waiting on shipment confirmation.",
        )
    assert job_store.load_jobs() == []


def test_create_job_rejects_heading_description(_jobs_path: Path) -> None:
    # A '## foo' description splits the section — the job silently vanishes.
    with pytest.raises(ValueError, match="heading"):
        jobs.create_job(
            id="user-bad2-2026-07-16",
            description="## check order",
            schedule="30 9 17 7 *",
            context="Waiting on shipment confirmation.",
        )
    assert job_store.load_jobs() == []


def test_create_job_context_length_checked_after_folding(_jobs_path: Path) -> None:
    # Newlines must not count toward the 10-char minimum.
    with pytest.raises(ValueError, match="10 characters"):
        jobs.create_job(
            id="user-short-2026-07-16",
            description="Check back",
            schedule="30 9 17 7 *",
            context="a\n\n\n\n\n\n\n\n\nb",
        )


def test_finish_job_folds_multiline_recap_and_file_still_parses(
    _jobs_path: Path,
) -> None:
    _write_jobs(
        _jobs_path,
        _job_text(job_id="user-ship", kind="one-time", status="fired"),
    )

    with freeze_time("2026-07-16T10:00:00"):
        jobs.finish_job(
            id="user-ship",
            status=STATUS_DONE,
            recap="order shipped\n- tracking: SF123",
        )

    loaded = job_store.load_jobs()
    assert loaded[0].execution_result == "order shipped - tracking: SF123"
    assert loaded[0].status == "done"
