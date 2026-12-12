"""Tests for `physiclaw.conductor.walk.suspension` — the one cross-wake file.

Unit pins for the module's own surface: the cheap `suspended_ref` peek
(the CLI/jobs-facing read that skips walk-state validation) and the
one-shot `clear_suspended`. The WAKE path — `setup.load_suspended`'s
corrupt-file and consumed-on-load behavior — has its own tests in
test_program.py; nothing here duplicates them.
"""

from __future__ import annotations

import json

import pytest

from physiclaw.conductor.drive import setup
from physiclaw.conductor.walk import suspension


def _write(text: str) -> None:
    p = suspension.suspended_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_clear_reports_whether_anything_was_there() -> None:
    assert suspension.clear_suspended() is False  # nothing to clear
    _write("{}")
    assert suspension.clear_suspended() is True
    assert not suspension.suspended_path().exists()


def test_ref_is_none_when_nothing_is_suspended() -> None:
    assert suspension.suspended_ref() is None


def test_ref_reads_the_pair_without_validating_the_rest() -> None:
    # `suspended_ref` is the cheap peek (jobs/CLI); it must not demand
    # the full walk-state schema the loader validates.
    _write(
        json.dumps(
            {"schema": suspension.SUSPENDED_SCHEMA, "app": "demo", "playbook": "buy"}
        )
    )
    assert suspension.suspended_ref() == ("demo", "buy")


def test_ref_rejects_excessive_checkpoint_nesting() -> None:
    _write(
        f'{{"schema":{suspension.SUSPENDED_SCHEMA},"app":"demo","playbook":"buy","extra":'
        + "[" * 256
        + "0"
        + "]" * 256
        + "}"
    )

    assert suspension.suspended_ref() is None


def test_incompatible_saved_walk_does_not_start_a_fresh_boot(mocker):
    discover = mocker.patch.object(setup, "discover")
    _write(json.dumps({"schema": 1, "app": "demo", "playbook": "buy", "paid": 45}))
    assert suspension.suspended_ref() is None
    assert setup.session_setup() == (None, {})
    discover.assert_not_called()
    (archive,) = suspension.suspended_path().parent.glob("suspended-*.json")
    assert json.loads(archive.read_text(encoding="utf-8"))["paid"] == 45


def test_ref_swallows_garbage_and_half_written_files() -> None:
    # A crash mid-write (or a hand-edit) must read as "nothing
    # suspended" — the peek is used from surfaces that must never
    # crash on a bad file.
    for text in ("not json{", "", json.dumps({"app": "demo"})):
        _write(text)
        assert suspension.suspended_ref() is None, text


@pytest.mark.parametrize(
    "document",
    [
        None,
        [],
        "scalar",
        1,
        {},
        {"schema": suspension.SUSPENDED_SCHEMA - 1, "app": "demo", "playbook": "buy"},
        {"schema": suspension.SUSPENDED_SCHEMA + 1, "app": "demo", "playbook": "buy"},
        {"schema": "1", "app": "demo", "playbook": "buy"},
        {"schema": suspension.SUSPENDED_SCHEMA, "app": 7, "playbook": "buy"},
        {"schema": suspension.SUSPENDED_SCHEMA, "app": "demo", "playbook": " "},
        {"schema": suspension.SUSPENDED_SCHEMA, "app": "a/b", "playbook": "buy"},
    ],
    ids=[
        "null",
        "list",
        "string",
        "number",
        "missing-schema",
        "old",
        "new",
        "text",
        "numeric-app",
        "blank-playbook",
        "slash-in-app",
    ],
)
def test_invalid_position_is_archived_without_building_a_walk(mocker, document) -> None:
    _write(json.dumps(document))
    path = suspension.suspended_path()
    load_spec = mocker.patch.object(setup, "load_spec")
    build = mocker.patch.object(setup, "build_program")

    assert suspension.suspended_ref() is None
    assert suspension.read_position(path) is None
    with pytest.raises(ValueError, match="no suspension this build can read"):
        suspension.read_suspended()
    resumed = setup.load_suspended()

    assert resumed is None
    assert not path.exists()
    (archive,) = path.parent.glob("suspended-*.json")
    assert json.loads(archive.read_text(encoding="utf-8")) == document
    load_spec.assert_not_called()
    build.assert_not_called()
