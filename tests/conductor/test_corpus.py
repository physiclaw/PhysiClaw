"""Tests for corpus extraction, validation, and the labeled-corpus round trip.

Mutation review accepts diagnostic-decoration changes and removing dataclass
freezing (this module never mutates items).
"""

from __future__ import annotations

import json
import re

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from physiclaw.common import paths
from physiclaw.common.listing import LISTING_HEADER
from physiclaw.conductor.bench import corpus

LISTING_A = f'{LISTING_HEADER}\n0 [text] "综合" [0.100,0.100,0.200,0.120] 0.90'
LISTING_B = f'{LISTING_HEADER}\n0 [text] "结算" [0.500,0.900,0.600,0.940] 0.90'


def test_session_listings_missing_session_raises() -> None:
    with pytest.raises(FileNotFoundError):
        corpus.session_listings(paths.sessions_dir() / "nope")


def test_corpus_round_trip(tmp_path) -> None:
    items = [
        corpus.CorpusItem(label="taobao.results", listing=LISTING_A),
        corpus.CorpusItem(label="other", listing=LISTING_B),
    ]
    p = tmp_path / "corpus.jsonl"

    corpus.write_corpus(p, items)

    assert corpus.read_corpus(p) == items
    assert "综合" in p.read_text(encoding="utf-8")


def test_read_corpus_names_bad_line(tmp_path) -> None:
    p = tmp_path / "corpus.jsonl"
    p.write_text('{"label": "a"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="bad corpus line"):
        corpus.read_corpus(p)


@pytest.mark.parametrize(
    "record",
    [
        None,
        [],
        42,
        "label",
        {},
        {"label": "a"},
        {"label": None, "listing": "text"},
        {"label": "a", "listing": []},
        {"label": 1, "listing": False},
    ],
)
def test_regression_invalid_corpus_record_names_file_and_line(tmp_path, record):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n" + json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=rf"{re.escape(str(path))}:2: bad corpus line"):
        corpus.read_corpus(path)


# Real file I/O can exceed Hypothesis's default deadline on a busy host.
@given(st.lists(st.tuples(st.text(), st.text()), max_size=12))
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_corpus_strings_round_trip_without_coercion(tmp_path, records):
    items = [corpus.CorpusItem(label, listing) for label, listing in records]
    path = tmp_path / "roundtrip.jsonl"

    corpus.write_corpus(path, items)

    assert corpus.read_corpus(path) == items


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_regression_unicode_line_separators_round_trip(tmp_path, separator):
    items = [corpus.CorpusItem("app.home", f"before{separator}after")]
    path = tmp_path / "unicode.jsonl"

    corpus.write_corpus(path, items)

    assert corpus.read_corpus(path) == items


def test_partition_splits_genuine_and_negatives() -> None:
    items = [
        corpus.CorpusItem(label="?", listing=LISTING_B),
        corpus.CorpusItem(label="taobao.results", listing=LISTING_A),
        corpus.CorpusItem(label="taobao.unknown-page", listing=LISTING_B),
        corpus.CorpusItem(label="other", listing=LISTING_B),
    ]

    by_page, negatives = corpus.partition(items, "taobao", {"results"})

    assert set(by_page) == {"results"} and len(by_page["results"]) == 1
    # a label that names no declared page counts as a hard negative;
    # '?' lines are ignored entirely.
    assert len(negatives) == 2
    assert by_page["results"][0].text == LISTING_A
    assert [screen.text for screen in negatives] == [LISTING_B, LISTING_B]


def test_session_listings_read_tool_results_in_order() -> None:
    sid = "20260101-000000-eeeeee"
    d = paths.sessions_dir() / sid
    d.mkdir(parents=True)
    events = [
        {"event": "env"},
        {"event": "tool_result", "text": None},
        {"event": "note", "text": LISTING_A},
        {"event": "tool_result", "text": LISTING_HEADER},
        {"event": "tool_result", "turn": 1, "name": "peek", "text": LISTING_B},
        {"event": "tool_result", "turn": 2, "name": "note", "text": "noted"},
        {"event": "tool_result", "turn": 3, "name": "tap", "text": LISTING_B},
        {"event": "tool_result", "turn": 4, "name": "tap", "text": LISTING_A},
    ]
    (d / "events.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n",
        encoding="utf-8",
    )
    assert corpus.session_listings(d) == [LISTING_B, LISTING_A]
    assert corpus.session_listings(d, deduplicate=False) == [
        LISTING_B,
        LISTING_B,
        LISTING_A,
    ]


def test_replay_requires_ordered_screen_results():
    sid = "20260101-000000-ffffff"
    directory = paths.sessions_dir() / sid
    directory.mkdir(parents=True)
    (directory / "events.jsonl").touch()
    with pytest.raises(ValueError, match="ordered tool results.*--listing"):
        corpus.session_listings(directory, deduplicate=False)
