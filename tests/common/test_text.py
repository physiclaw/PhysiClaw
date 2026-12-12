"""Tests for `physiclaw.common.text` — UTF-8 (+ LF) text I/O helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from physiclaw.common.text import (
    append_line,
    append_text,
    clip,
    event_count,
    iter_jsonl,
    json_span,
    load_json,
    read_text,
    validate_json_value,
    write_text,
    write_text_atomic,
)


@pytest.mark.parametrize(
    "limit,expected", [(-1, ""), (0, ""), (1, "…"), (2, "a…"), (3, "abc")]
)
def test_clip_includes_ellipsis_in_budget(limit, expected):
    assert clip("abc", limit) == expected


def test_predecoded_json_accepts_the_same_values_and_depth_as_text():
    value: object = [{"values": [True, 2, 1.25, None, "text", []]}]

    validate_json_value(value, max_depth=4)

    with pytest.raises(ValueError, match="nesting exceeds 3"):
        validate_json_value(value, max_depth=3)


def test_load_json_normalizes_decoder_recursion_errors():
    data = "[" * 10_000 + "0" + "]" * 10_000

    with pytest.raises(ValueError, match="nesting"):
        load_json(data)


def test_event_count_preserves_integer_coercion() -> None:
    class Count:
        def __int__(self) -> int:
            return 7

    assert event_count(Count()) == 7
    assert event_count(b"3") == 3
    assert event_count(None) == 0
    with pytest.raises(TypeError):
        event_count(object())


def test_write_then_read_roundtrips_utf8(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    write_text(path, "伦敦 — 14°")

    assert read_text(path) == "伦敦 — 14°"
    # Bytes are UTF-8, not a locale codepage.
    assert path.read_bytes().decode("utf-8") == "伦敦 — 14°"


@pytest.mark.parametrize("failure", ["write", "replace", "unicode"])
def test_atomic_text_failure_preserves_existing_file(tmp_path, mocker, failure):
    directory = tmp_path / "records"
    directory.mkdir()
    path = directory / "memory.md"
    path.write_bytes("已有记忆\r\n".encode())
    original = path.read_bytes()
    if failure == "write":
        write_bytes = Path.write_bytes

        def partial_write(target, data):
            write_bytes(target, data[:3])
            raise OSError("disk full")

        mocker.patch.object(Path, "write_bytes", partial_write)
    elif failure == "replace":
        mocker.patch.object(Path, "replace", side_effect=OSError("cannot replace"))

    with pytest.raises((OSError, UnicodeEncodeError)):
        write_text_atomic(path, chr(0xD800) if failure == "unicode" else "new memory")

    assert path.read_bytes() == original
    assert list(directory.iterdir()) == [path]


def test_atomic_text_roundtrips_utf8_and_replaces_complete_contents(tmp_path):
    directory = tmp_path / "records"
    directory.mkdir()
    path = directory / "memory.md"
    write_text_atomic(path, "旧记忆\n")
    write_text_atomic(path, "新记忆\nsecond line\n")

    assert path.read_bytes() == "新记忆\nsecond line\n".encode()
    assert list(directory.iterdir()) == [path]


def test_append_text_utf8(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    append_text(path, "a\n")
    append_text(path, "b\n")

    assert read_text(path) == "a\nb\n"


def test_write_text_pins_lf_newlines(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    write_text(path, "line1\nline2\n")

    raw = path.read_bytes()
    assert b"\r\n" not in raw  # never CRLF, even on Windows
    assert raw == b"line1\nline2\n"


@pytest.mark.parametrize(
    "invalid", [chr(0xD800), chr(0xDFFF), "valid prefix" + chr(0xDC00)]
)
def test_regression_write_text_invalid_unicode_preserves_existing_file(
    tmp_path: Path, invalid: str
) -> None:
    path = tmp_path / "state.md"
    path.write_bytes("保留已有内容\r\n".encode())
    before = path.read_bytes()

    with pytest.raises(UnicodeEncodeError):
        write_text(path, invalid)

    assert path.read_bytes() == before


def test_regression_write_text_invalid_unicode_does_not_create_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "state.md"

    with pytest.raises(UnicodeEncodeError):
        write_text(path, chr(0xD800))

    assert not path.exists()


@pytest.mark.parametrize("needle", [None, "keep"])
def test_regression_iter_jsonl_recovers_after_invalid_utf8(tmp_path, needle) -> None:
    path = tmp_path / "events.jsonl"
    path.write_bytes(
        b'{"keep": 1}\n{"keep": "\xff"}\n{"keep": 2}\n'
        b'null\n[]\n42\n{"torn":\n{"keep": 3}\n'
    )

    records = list(iter_jsonl(path, needle))

    assert records == [{"keep": 1}, {"keep": 2}, {"keep": 3}]


def test_iter_jsonl_filters_before_parsing(tmp_path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"kind": "other"}\n{"kind": "保留"}\n', encoding="utf-8")

    records = list(iter_jsonl(path, "保留"))

    assert records == [{"kind": "保留"}]


def test_iter_jsonl_missing_file_yields_nothing(tmp_path) -> None:
    path = tmp_path / "missing.jsonl"

    records = list(iter_jsonl(path))

    assert records == []


@pytest.mark.parametrize("opener,closer", [("[", "]"), ('{"value":', "}")])
def test_load_json_accepts_256_nested_containers(opener, closer):
    encoded = opener * 256 + "0" + closer * 256

    result = load_json(encoded)

    assert json.dumps(result, separators=(",", ":")) == encoded


@pytest.mark.parametrize("opener,closer", [("[", "]"), ('{"value":', "}")])
def test_load_json_rejects_257_nested_containers(opener, closer):
    encoded = opener * 257 + "0" + closer * 257

    with pytest.raises(ValueError, match="nesting exceeds 256"):
        load_json(encoded)


def test_load_json_does_not_confuse_container_count_or_string_content_with_depth():
    value = [{"brackets": "[" * 300, "quoted": '"\\'}] * 300

    result = load_json(json.dumps(value).encode())

    assert result == value


def test_json_span_excessive_nesting_returns_none():
    text = "[" * 10000 + "0" + "]" * 10000

    result = json_span(text, "[", "]")

    assert result is None


def test_iter_jsonl_skips_excessive_nesting_and_keeps_later_records(tmp_path):
    path = tmp_path / "events.jsonl"
    nested = '{"payload":' + "[" * 10000 + "0" + "]" * 10000 + "}"
    path.write_text('{"keep": 1}\n' + nested + '\n{"keep": 2}\n', encoding="utf-8")

    records = list(iter_jsonl(path))

    assert records == [{"keep": 1}, {"keep": 2}]


@pytest.mark.parametrize(
    "before, expected",
    [
        (b"", "新事实\n".encode()),
        (b"old", "old\n新事实\n".encode()),
        (b"old\n", "old\n新事实\n".encode()),
        (b"old\r\n", "old\r\n新事实\n".encode()),
        (b"old\r", "old\r新事实\n".encode()),
        ("旧事实".encode(), "旧事实\n新事实\n".encode()),
    ],
)
def test_append_line_preserves_bytes_and_starts_a_new_utf8_line(
    tmp_path, before, expected
):
    path = tmp_path / "facts.md"
    path.write_bytes(before)

    append_line(path, "新事实")

    assert path.read_bytes() == expected


def test_append_line_creates_missing_file_without_leading_blank_line(tmp_path):
    path = tmp_path / "facts.md"

    append_line(path, "new fact")

    assert path.read_bytes() == b"new fact\n"


def test_append_line_invalid_unicode_preserves_existing_bytes(tmp_path):
    path = tmp_path / "facts.md"
    path.write_bytes(b"old")

    with pytest.raises(UnicodeEncodeError):
        append_line(path, chr(0xD800))

    assert path.read_bytes() == b"old"


def test_append_line_invalid_unicode_does_not_create_file(tmp_path):
    path = tmp_path / "facts.md"

    with pytest.raises(UnicodeEncodeError):
        append_line(path, chr(0xD800))

    assert not path.exists()
