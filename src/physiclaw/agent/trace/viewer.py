"""Build the HTML session viewer from saved events, model requests, and logs.

Records are grouped by turn. Images use session-relative paths so Studio and
exported sessions can display the same page.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import NotRequired, Required, TypedDict

from physiclaw.agent.trace.format import (
    CALL_WORDS,
    SENTINEL_WORDS,
    describe_call,
    fmt_tokens,
    note_text,
    summarize_event,
)
from physiclaw.agent.trace.store import recent_sessions
from physiclaw.agent.trace.trace import WARNING_EVENTS, WARNING_WORDS
from physiclaw.common.assets import STATIC_DIR
from physiclaw.common.logger.session_artifacts import iso_now
from physiclaw.common.text import json_object, read_text, write_text_atomic
from physiclaw.contract.wire import ReplyGist, image_ref, leaf_blocks, reply_gist

VIEWER_FILE = "session.html"
_TEMPLATE = STATIC_DIR / "trace" / "viewer.html"
_TURN_LINE = re.compile(r"\bturn (\d+)\b")
_NARRATIVE = ("notes.md", "runtime.log", "server.log", "summary.json")


class _Record(TypedDict, total=False):
    src: Required[str]
    line: Required[int]
    rec: Required[dict[str, object]]
    at: str
    warn: bool
    words: str
    summary: str
    title: str
    frames: list[str]
    note: str
    reason: str
    gist: ReplyGist
    unformatted: bool
    new_from: int
    carried: int


class _TurnGroup(TypedDict):
    turn: int | None
    records: list[_Record]
    t: str
    t_end: NotRequired[str]


class _DisplayGroup(_TurnGroup):
    runtime: list[str]


class _FileEntry(TypedDict):
    name: str
    bytes: int


class _Words(TypedDict):
    calls: dict[str, str]
    sentinels: dict[str, dict[str, str]]
    tokens: dict[str, str]


class ViewerModel(TypedDict):
    sid: str
    generated_at: str
    summary: dict[str, object] | None
    files: list[_FileEntry]
    groups: list[_DisplayGroup]
    narrative: dict[str, str]
    sessions: list[dict[str, object]] | None
    words: _Words
    review_url: NotRequired[str]


def load(
    session_dir: Path, sessions: list[dict[str, object]] | None = None
) -> ViewerModel:
    """The viewer's model of one session dir: both streams merged by time
    and grouped by turn, each record stamped with its words (`_stamp`);
    `sessions` is the served page's picker (None for the static copy)."""
    records = _records(session_dir / "events.jsonl", "events") + _records(
        session_dir / "model.jsonl", "wire"
    )
    # Same clock, millisecond stamps; ties keep events before wire and
    # both in file order, so a turn's request precedes its response.
    records.sort(key=lambda r: r["at"])
    _mark_request_deltas(records)
    groups: dict[int | None, _TurnGroup] = {}
    current: int | None = None
    for r in records:
        turn = r["rec"].get("turn")
        if type(turn) is int:
            current = turn
        group = groups.setdefault(
            current, {"turn": current, "records": [], "t": r["at"]}
        )
        group["records"].append(r)
        group["t_end"] = r["at"]
        del r["at"]
        try:
            _stamp(r)
        except (TypeError, ValueError, AttributeError, KeyError, OverflowError):
            # Formatting is optional; a damaged record must remain inspectable.
            r["unformatted"] = True
            r["warn"] = True
    narrative = {name: _read(session_dir / name) for name in _NARRATIVE}
    by_turn = _runtime_by_turn(narrative["runtime.log"])
    summary = json_object(narrative["summary.json"])
    usage = (summary or {}).get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    return {
        "sid": session_dir.name,
        "generated_at": iso_now(),
        "summary": summary,
        "files": _inventory(session_dir),
        "groups": [
            {**group, "runtime": by_turn.get(turn, [])}
            for turn, group in groups.items()
        ],
        "narrative": narrative,
        "sessions": sessions,
        "words": {
            "calls": CALL_WORDS,
            "sentinels": SENTINEL_WORDS,
            "tokens": {
                k: fmt_tokens(usage[k])
                for k in ("input_tokens", "output_tokens")
                if isinstance(usage.get(k), int)
            },
        },
    }


def recent(sessions_root: Path, limit: int = 50) -> list[dict[str, object]]:
    """The picker's rows: the newest sessions' ids and outcomes."""
    return [
        {"sid": s["sid"], "outcome": s.get("outcome") or {}}
        for s in recent_sessions(sessions_root, limit)
    ]


def render(model: ViewerModel | dict[str, object]) -> str:
    """The viewer page with `model` embedded — the JSON is escaped so no
    record text can close the script block."""
    # ASCII escapes also preserve lone surrogates from a damaged JSON string
    # without making the HTML impossible to encode as UTF-8.
    data = json.dumps(model, allow_nan=False).replace("<", "\\u003c")
    return read_text(_TEMPLATE).replace("__SESSION_JSON__", data)


def write(session_dir: Path) -> Path:
    """Write the static viewer page into the session dir and return its
    path."""
    out = session_dir / VIEWER_FILE
    write_text_atomic(out, render(load(session_dir)))
    return out


def _stamp(r: _Record) -> None:
    """The words and frames the page shows for this record, from the
    modules that own them — the page carries no vocabulary of its own."""
    rec = r["rec"]
    if r["src"] == "events":
        name = rec.get("event")
        if name in WARNING_EVENTS:
            r["warn"] = True
            r["words"] = WARNING_WORDS[name]
        line = summarize_event({**rec, "turn": None})
        if line:
            r["summary"] = line
        if name == "tool_result":
            args = rec.get("arguments")
            if not isinstance(args, dict):
                args = {}
            r["title"] = describe_call(str(rec.get("name", "?")), args)
            images = rec.get("images") or []
            if not isinstance(images, list):
                raise ValueError("tool result images must be a list")
            r["frames"] = [p for p in images if isinstance(p, str)]
            if rec.get("name") == "note":
                r["note"] = note_text(args)
        return
    kind = rec.get("kind")
    # A turn's request and a micro record carry their frames the same
    # way (scrubbed refs in typed blocks), under different keys.
    sent = rec.get("messages") if kind == "request" else rec.get("request")
    if kind in ("request", "micro") and isinstance(sent, list):
        r["frames"] = [
            ref
            for m in sent
            if isinstance(m, dict)
            for b in leaf_blocks(m.get("content", m.get("output")))
            if (ref := image_ref(b))
        ]
    if kind in ("response", "micro") and isinstance(raw := rec.get("raw"), dict):
        gist = reply_gist(raw)
        if gist is not None:
            r["gist"] = gist
        reason = rec.get("reason")
        if reason:
            r["reason"] = str(reason)


def _records(path: Path, src: str) -> list[_Record]:
    """Every line of one stream as `{src, line, rec}`; a line that is not
    JSON stays in as `{"unparsed": ...}` rather than vanishing. `at` is
    the sort key: the record's own stamp, or its predecessor's for a
    line without one, so it keeps its place in the file."""
    out: list[_Record] = []
    if not _session_file(path, path.parent):
        return out
    at = ""
    try:
        with path.open(encoding="utf-8", errors="backslashreplace") as f:
            for n, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                rec = json_object(line)
                if rec is None:
                    rec = {"unparsed": line}
                at = str(rec.get("t") or at)
                out.append({"src": src, "line": n, "rec": rec, "at": at})
    except OSError:  # missing, unreadable, or purged while the page was loading
        pass
    return out


def _mark_request_deltas(records: Iterable[_Record]) -> None:
    """Mark each wire request with `new_from`, the index of its first
    message that differs from the previous request's, and `carried`, how
    many the previous request had. `new_from == carried` is the usual
    turn (the old array plus the news); less means the history itself
    changed from there (compaction, a stub for an old frame). Cache
    breakpoints move every turn and are not a change."""
    prev: list[object] = []
    for r in records:
        rec = r["rec"]
        if r["src"] != "wire" or rec.get("kind") != "request":
            continue
        msgs = rec.get("messages")
        if not isinstance(msgs, list):
            continue
        cur = [_without_cache_marks(m) for m in msgs]
        same = 0
        for a, b in zip(prev, cur, strict=False):
            if a != b:
                break
            same += 1
        r["new_from"], r["carried"] = same, len(prev)
        prev = cur


def _without_cache_marks(message: object) -> object:
    if not isinstance(message, dict):
        return message
    field = "output" if message.get("type") == "function_call_output" else "content"
    content = message.get(field)
    if not isinstance(content, list):
        return message
    return {
        **message,
        field: [
            {
                k: v
                for k, v in b.items()
                if k not in {"cache_control", "prompt_cache_breakpoint"}
            }
            if isinstance(b, dict)
            else b
            for b in content
        ],
    }


def _runtime_by_turn(text: str) -> dict[int | None, list[str]]:
    """runtime.log lines keyed by the turn they name; lines naming none go
    under null."""
    out: dict[int | None, list[str]] = {}
    for line in text.splitlines():
        m = _TURN_LINE.search(line)
        key = int(m.group(1)) if m else None
        out.setdefault(key, []).append(line)
    return out


def _inventory(session_dir: Path) -> list[_FileEntry]:
    files: list[_FileEntry] = []
    for p in sorted(session_dir.rglob("*")):
        try:
            if p.name != VIEWER_FILE and _session_file(p, session_dir):
                files.append(
                    {
                        "name": p.relative_to(session_dir).as_posix(),
                        "bytes": p.stat().st_size,
                    }
                )
        except OSError:  # retention or a concurrent writer can remove a file
            continue
    return files


def _read(path: Path) -> str:
    if not _session_file(path, path.parent):
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="backslashreplace")
    except OSError:
        return ""


def _session_file(path: Path, directory: Path) -> bool:
    """Keep recorded content inside its directory, including resolved aliases."""
    try:
        return path.resolve().is_relative_to(directory.resolve()) and path.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


__all__ = ["VIEWER_FILE", "ViewerModel", "load", "recent", "render", "write"]
