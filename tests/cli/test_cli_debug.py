"""Tests for `physiclaw debug` — the one-command debug runner: task
seeding + staged replies, the armed wake, the reset, and the
server-start path (no live server → become one, in debug mode). An
autouse stub fakes a live server so no test ever starts a real one.

"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from physiclaw.agent.hooks.debug import debug_wake, wake_path
from physiclaw.cli import app
from physiclaw.cli.debug import debug
from physiclaw.common import runtime_state
from physiclaw.common.config import DEBUG_ENV_VAR, MACRO_FAILURE_ENV_VAR
from physiclaw.common.debug_script import USER
from physiclaw.debug import thread as vthread
from physiclaw.port.locks import FileLockBusy
from tests.support.assertions import present
from tests.symlink_helpers import symlink_to

runner = CliRunner()


@pytest.fixture(autouse=True)
def _live_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default every test to "a server is already running" so `--task`
    never starts a real one; the server-start tests override this."""
    monkeypatch.setattr(runtime_state, "read_live", lambda: {"pid": 1})


def test_task_with_live_server_prints_the_debug_hint() -> None:
    result = runner.invoke(app, ["debug", "--task", "buy milk", "--no-wake"])

    assert result.exit_code == 0
    assert "only in debug mode" in result.output


def test_task_with_no_live_server_starts_one_in_debug_mode(
    mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_state, "read_live", lambda: None)
    mocker.patch.dict("os.environ")  # snapshot: the command exports env flags
    server_spy = mocker.patch("physiclaw.cli.server.server")

    result = runner.invoke(app, ["debug", "--task", "buy milk"])

    assert result.exit_code == 0
    assert "macro aborts request server shutdown" in result.output
    server_spy.assert_called_once_with(hot_start=True)
    import os

    assert os.environ.get(DEBUG_ENV_VAR) == "1"
    assert os.environ.get(MACRO_FAILURE_ENV_VAR) == "1"  # the debug default


def test_no_macro_failure_leaves_the_halt_unarmed(
    mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_state, "read_live", lambda: None)
    monkeypatch.delenv(MACRO_FAILURE_ENV_VAR, raising=False)
    mocker.patch.dict("os.environ")
    mocker.patch("physiclaw.cli.server.server")

    result = runner.invoke(app, ["debug", "--task", "buy milk", "--no-macro-failure"])

    assert result.exit_code == 0
    import os

    assert os.environ.get(DEBUG_ENV_VAR) == "1"
    assert os.environ.get(MACRO_FAILURE_ENV_VAR) is None


def test_no_flags_is_an_error() -> None:
    result = runner.invoke(app, ["debug"])

    assert result.exit_code != 0


def test_task_seeds_thread_stages_replies_and_arms_a_wake() -> None:
    result = runner.invoke(app, ["debug", "--task", "buy milk", "--reply", "ok"])

    assert result.exit_code == 0
    thread = vthread.load()
    assert thread.bubbles == [vthread.Bubble(sender=USER, text="buy milk")]
    assert thread.staged == ["ok"]
    assert json.loads(wake_path().read_text(encoding="utf-8"))["description"]


def test_python_call_with_task_uses_default_options() -> None:
    debug(task="buy milk")

    thread = vthread.load()
    assert thread.bubbles == [vthread.Bubble(sender=USER, text="buy milk")]
    assert thread.staged == []
    assert wake_path().exists()


def test_task_no_wake_leaves_the_trigger_unarmed() -> None:
    result = runner.invoke(app, ["debug", "--task", "buy milk", "--no-wake"])

    assert result.exit_code == 0
    assert not wake_path().exists()


def test_replacing_task_without_wake_discards_pending_trigger(monkeypatch):
    monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    debug(task="first")

    debug(task="replacement", wake=False)

    assert not wake_path().exists()
    assert debug_wake() is None
    assert vthread.load().bubbles == [vthread.Bubble(USER, "replacement")]


def test_replacement_during_claim_does_not_wake_for_old_task(monkeypatch):
    from physiclaw.agent.hooks import debug as hook
    from physiclaw.common.text import read_text

    monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    debug(task="same text")

    def replace_while_reading(path):
        if path != vthread.thread_path():
            debug(task="same text", reply=["new script"])
        return read_text(path)

    with monkeypatch.context() as patch:
        patch.setattr(hook, "read_text", replace_while_reading)
        stale = debug_wake()

    assert stale is None
    assert (
        present(debug_wake()).description == "debug: user sent a message: 'same text'"
    )
    assert debug_wake() is None


def test_reply_wake_still_belongs_to_task_after_thread_updates(monkeypatch):
    from physiclaw.conductor.walk import suspension

    monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    monkeypatch.setattr(
        suspension,
        "suspended_ref",
        lambda: ("demo", "flow") if vthread.load().staged == ["reply"] else None,
    )
    debug(task="first", wake=False)
    debug(reply=["reply"])

    vthread.record_send("ask")
    vthread.peek_bubbles()

    assert present(debug_wake()).description == "debug: user replied"
    assert debug_wake() is None


def test_staging_on_legacy_script_keeps_its_pending_wake(monkeypatch):
    from physiclaw.common.logger import write_json_atomic

    monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    vthread.thread_path().parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(vthread.thread_path(), {"schema": 1, "bubbles": [], "staged": []})
    write_json_atomic(wake_path(), {"description": "original wake"})

    debug(reply=["later"])

    assert present(debug_wake()).description == "original wake"
    assert vthread.load().staged == ["later"]


def test_task_resets_a_previous_script() -> None:
    runner.invoke(app, ["debug", "--task", "buy milk", "--reply", "ok"])

    runner.invoke(app, ["debug", "--task", "buy eggs"])

    thread = vthread.load()
    assert thread.bubbles == [vthread.Bubble(sender=USER, text="buy eggs")]
    assert thread.staged == []


def test_staging_cannot_overwrite_an_unreadable_script():
    vthread.seed("task", [])
    path = vthread.thread_path()
    path.write_bytes(b'{"schema":99,"staged":["old"]}')

    result = runner.invoke(app, ["debug", "--reply", "later"])

    assert result.exit_code == 1 and "could not update debug thread" in result.stderr
    assert path.read_bytes() == b'{"schema":99,"staged":["old"]}'
    assert not wake_path().exists()


def test_reply_alone_stages_without_arming_a_wake() -> None:
    runner.invoke(app, ["debug", "--task", "buy milk", "--no-wake"])

    result = runner.invoke(app, ["debug", "--reply", "ok"])

    assert result.exit_code == 0
    assert vthread.load().staged == ["ok"]
    assert not wake_path().exists()


def test_reply_wakes_a_suspended_walk() -> None:
    from physiclaw.common.logger import write_json_atomic
    from physiclaw.conductor.walk.suspension import SUSPENDED_SCHEMA, suspended_path

    suspended_path().parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        suspended_path(),
        {"schema": SUSPENDED_SCHEMA, "app": "demo", "playbook": "flow", "idx": 0},
    )

    result = runner.invoke(app, ["debug", "--reply", "ok"])

    assert result.exit_code == 0
    assert wake_path().exists()


def test_status_reports_the_script_state() -> None:
    runner.invoke(app, ["debug", "--task", "buy milk", "--reply", "ok"])

    result = runner.invoke(app, ["debug", "--status"])

    assert "buy milk" in result.output
    assert "ok" in result.output
    assert "wake armed: True" in result.output
    assert "suspended walk: False" in result.output


def test_invalid_suspended_reference_does_not_arm_a_reply_wake():
    from physiclaw.common.logger import write_json_atomic
    from physiclaw.conductor.walk.suspension import SUSPENDED_SCHEMA, suspended_path

    suspended_path().parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        suspended_path(), {"schema": SUSPENDED_SCHEMA, "app": "demo", "playbook": " "}
    )
    result = runner.invoke(app, ["debug", "--reply", "later"])

    assert result.exit_code == 0
    assert vthread.load().staged == ["later"]
    assert not wake_path().exists()
    assert "suspended walk: False" in runner.invoke(app, ["debug", "--status"]).stdout


def test_clear_drops_thread_and_wake() -> None:
    runner.invoke(app, ["debug", "--task", "buy milk"])

    result = runner.invoke(app, ["debug", "--clear"])

    assert result.exit_code == 0
    assert vthread.load() == vthread.Thread() and not wake_path().exists()


@pytest.mark.parametrize("inherited", ["1", "0", "false", ""])
def test_regression_no_macro_failure_clears_inherited_halt(
    mocker, monkeypatch: pytest.MonkeyPatch, inherited: str
) -> None:
    monkeypatch.setattr(runtime_state, "read_live", lambda: None)
    monkeypatch.setenv(MACRO_FAILURE_ENV_VAR, inherited)
    mocker.patch.dict("os.environ")
    observed = []
    mocker.patch(
        "physiclaw.cli.server.server",
        side_effect=lambda **kwargs: observed.append(
            os.environ.get(MACRO_FAILURE_ENV_VAR)
        ),
    )

    result = runner.invoke(app, ["debug", "--task", "test", "--no-macro-failure"])

    assert result.exit_code == 0
    assert observed == [None]
    assert "macro aborts request server shutdown" not in result.stdout


def test_regression_clear_tolerates_wake_consumed_concurrently(mocker) -> None:
    vthread.seed("test", [])
    wake_path().write_text("{}", encoding="utf-8")
    unlink = Path.unlink
    target = wake_path()

    def consume_before_unlink(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if path == target:
            raise FileNotFoundError("wake already consumed")

    mocker.patch.object(Path, "unlink", consume_before_unlink)

    result = runner.invoke(app, ["debug", "--clear"])

    assert result.exit_code == 0
    assert not vthread.thread_path().exists()
    assert not wake_path().exists()


@pytest.mark.parametrize("marker", ["thread.json", "wake.json"])
def test_regression_clear_removes_dangling_markers(tmp_path, marker) -> None:
    wake_path().parent.mkdir(parents=True)
    path = wake_path().with_name(marker)
    symlink_to(path, tmp_path / "missing")

    result = runner.invoke(app, ["debug", "--clear"])

    assert result.exit_code == 0
    assert marker in result.stdout
    assert not path.is_symlink()


def test_regression_clear_reports_deletion_error(mocker) -> None:
    vthread.seed("keep", [])
    mocker.patch.object(Path, "unlink", side_effect=PermissionError("denied"))

    result = runner.invoke(app, ["debug", "--clear"])

    assert result.exit_code == 1
    assert "denied" in result.stderr
    assert "cleared:" not in result.stdout
    assert vthread.thread_path().exists()


def test_clear_missing_markers_is_successful() -> None:
    result = runner.invoke(app, ["debug", "--clear"])

    assert result.exit_code == 0
    assert "nothing to clear" in result.stdout


def test_live_server_does_not_change_debug_flags_or_start_another(mocker, monkeypatch):
    monkeypatch.setenv(DEBUG_ENV_VAR, "existing")
    monkeypatch.setenv(MACRO_FAILURE_ENV_VAR, "existing")
    server = mocker.patch("physiclaw.cli.server.server")

    result = runner.invoke(app, ["debug", "--task", "test", "--no-macro-failure"])

    assert result.exit_code == 0
    assert os.environ[DEBUG_ENV_VAR] == "existing"
    assert os.environ[MACRO_FAILURE_ENV_VAR] == "existing"
    server.assert_not_called()


def test_reply_no_wake_preserves_suspended_walk_without_trigger() -> None:
    from physiclaw.common.logger import write_json_atomic
    from physiclaw.conductor.walk.suspension import SUSPENDED_SCHEMA, suspended_path

    suspended_path().parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        suspended_path(),
        {"schema": SUSPENDED_SCHEMA, "app": "demo", "playbook": "flow"},
    )

    result = runner.invoke(app, ["debug", "--reply", "yes", "--no-wake"])

    assert result.exit_code == 0
    assert not wake_path().exists()
    assert vthread.load().staged == ["yes"]
    assert suspended_path().exists()


def test_status_reports_suspended_reference() -> None:
    from physiclaw.common.logger import write_json_atomic
    from physiclaw.conductor.walk.suspension import SUSPENDED_SCHEMA, suspended_path

    suspended_path().parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        suspended_path(),
        {"schema": SUSPENDED_SCHEMA, "app": "demo", "playbook": "flow"},
    )

    result = runner.invoke(app, ["debug", "--status"])

    assert result.exit_code == 0
    assert "suspended walk: demo/flow" in result.stdout


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(task=st.text(max_size=60), replies=st.lists(st.text(max_size=40), max_size=4))
def test_seed_roundtrips_task_and_replies(task, replies):
    args = ["debug", "--task", task, "--no-wake"]
    args.extend(arg for reply in replies for arg in ("--reply", reply))

    result = runner.invoke(app, args)

    assert result.exit_code == 0
    assert vthread.load() == vthread.Thread([vthread.Bubble(USER, task)], replies)
    assert not wake_path().exists()


def test_reply_appends_without_resetting_existing_thread():
    vthread.seed("initial task", ["first"])

    result = runner.invoke(app, ["debug", "--reply", "second", "--reply", "third"])

    assert result.exit_code == 0
    assert vthread.load() == vthread.Thread(
        [vthread.Bubble(USER, "initial task")], ["first", "second", "third"]
    )


@pytest.mark.parametrize(
    "arguments", [["--task", "new task"], ["--reply", "reply"], ["--clear"]]
)
@pytest.mark.parametrize(
    "error", [FileLockBusy("lock is held"), PermissionError("denied")]
)
def test_busy_or_unwritable_thread_is_reported_without_waking(mocker, arguments, error):
    vthread.seed("existing", ["keep"])
    mocker.patch.object(vthread, "exclusive_file_lock", side_effect=error)
    server = mocker.patch("physiclaw.cli.server.server")

    result = runner.invoke(app, ["debug", *arguments])

    assert result.exit_code == 1
    assert str(error) in result.stderr
    assert vthread.load() == vthread.Thread(
        [vthread.Bubble(USER, "existing")], ["keep"]
    )
    assert not wake_path().exists()
    server.assert_not_called()
