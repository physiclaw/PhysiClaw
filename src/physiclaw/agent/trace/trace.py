"""`Trace` — session events, summaries, notes and diagnostic capture."""

import base64
import json
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any, TextIO

from physiclaw.agent.trace import store
from physiclaw.agent.trace.format import (
    MIRRORED_EVENTS,
    _end_footer,
    session_footer,
    summarize_event,
    usage_summary,
)
from physiclaw.common import paths
from physiclaw.common.logger import (
    SessionLogSidecars,
    append_stats,
    build_summary,
    ensure_readme,
    env_snapshot,
    iso_now,
    write_json_atomic,
)
from physiclaw.common.logger.session_artifacts import SessionSummary
from physiclaw.common.text import event_count
from physiclaw.contract.dto import USAGE_BUCKETS, USAGE_CALL_TURN, ImageBlock, TextBlock

log = logging.getLogger(__name__)


class Trace:
    """Per-session events.jsonl, summary.json and process diagnostics.

    One instance per session. Events are saved whole and feed the summary
    accumulator. Model usage and decisions also reach the process log;
    `physiclaw logs` renders a readable narrative from the saved events.
    `close()` writes summary.json, aggregate stats and the task outcome.
    """

    def __init__(self, session_id: str, images: "store.Images") -> None:
        self.session_id = session_id
        d = store._session_dir(session_id)
        d.mkdir(parents=True, exist_ok=True)
        # The session's frame store — the wire log holds the same one, so
        # a frame filed here is what a request's scrub references.
        self._images = images
        ensure_readme(paths.sessions_dir(), store.SESSIONS_README)
        # Session-owned stream, released by close() after the final event.
        self._events = open(d / "events.jsonl", "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        # Self-containment: runtime.log (process log mirror) + server.log
        # (the server's log for this session's window) via the shared
        # sidecars, plus a human-readable per-turn note history — so a
        # shared session dir explains itself without the terminal or `jq`.
        self._sidecars = SessionLogSidecars(d)
        self._notes = self._open_notes(d / "notes.md")
        self._summary = _Summary(session_id)
        self._closed = False
        self._primary_model: object = None
        # First line of every session: the environment it ran in —
        # crash-safe (flushed now), so even a killed session is
        # self-describing.
        self.write({"event": "env", **env_snapshot()})

    @property
    def turn(self) -> int | None:
        """The turn in progress — the highest turn any event named so
        far (the host opens a turn before asking any producer), or
        None before the first. `write` stamps every `usage` event with
        it, whoever made the call (the loop, a conductor decision,
        curation)."""
        t = self._summary.max_turn
        return t if t >= 0 else None

    def _open_notes(self, path: Path) -> TextIO | None:
        """Open the per-turn note-history file and write its header.
        Fail-open (returns None) — a note-log failure must never sink a
        session."""
        f = None
        try:
            f = open(  # noqa: SIM115 -- ownership transfers to this session's close().
                path, "a", encoding="utf-8", errors="backslashreplace", newline="\n"
            )
            f.write(f"# Session {self.session_id} — note history\n\n")
            f.flush()
            return f
        except OSError:
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
            log.debug("notes.md open failed", exc_info=True)
            return None

    def write(self, event: dict[str, object]) -> bool:
        """Record diagnostics; acknowledge the event and all attached images.

        Persistence failures leave the live summary and ordinary caller running.
        """
        if event.get("event") == "wake":
            self._primary_model = event.get("model_ref")
        if event.get("event") == "usage":
            # The trace owns turns: a model call's account is stamped
            # with the turn in progress here, whoever made the call.
            event["turn"] = self.turn
        persisted = self._write_event(event)
        self._summary.observe(event)
        self._append_note(event)
        if event.get("event") not in MIRRORED_EVENTS:
            return persisted
        # Each provider call owns one token notice. A micro_call records
        # the decision separately, without repeating that call's account.
        is_usage = event["event"] == "usage"
        fields = {
            "console": is_usage,
            "event": event["event"],
            "turn": event.get("turn"),
            "session_id": self.session_id,
        }
        if is_usage:
            fields.update(
                console_message=usage_summary(
                    event, include_model=event.get("model") != self._primary_model
                ),
                model_ref=event.get("model"),
                input_tokens=event_count(event.get("input")),
                output_tokens=event_count(event.get("output")),
                duration_ms=event.get("elapsed_ms"),
            )
        log.info("%s", summarize_event(event), extra=fields)
        return persisted

    def _append_note(self, event: Mapping[str, object]) -> None:
        """Append a `note` tool_result's summary to notes.md — the
        session's story in the agent's own words, one line per turn.
        Fail-open; newlines in a summary are flattened to keep one line
        per turn."""
        if (
            self._notes is None
            or event.get("event") != "tool_result"
            or event.get("name") != "note"
        ):
            return
        arguments = event.get("arguments")
        if not isinstance(arguments, Mapping):
            return
        summary = arguments.get("summary")
        if not summary:
            return
        turn = event.get("turn")
        pfx = f"turn {turn}" if turn is not None else "note"
        line = " ".join(str(summary).split())
        try:
            self._notes.write(f"- {pfx} — {line}\n")
            self._notes.flush()
        except OSError:
            log.debug("notes.md append failed", exc_info=True)

    def close(self) -> None:
        """Finalize the session: summary.json, END footer, close files.
        Idempotent, and OSError-safe — a full disk must not turn a DONE
        session into a crash."""
        if self._closed:
            return
        self._closed = True
        try:
            summary = self._summary.finalize(
                images=_count_images(self.session_id),
            )
            try:
                write_json_atomic(
                    store._session_dir(self.session_id) / "summary.json", summary
                )
            except OSError:
                # The durable stats and diagnostic outcome have independent sinks;
                # losing this session's summary must not suppress them too.
                log.warning("session summary write failed", exc_info=True)
            append_stats(paths.LOG_DIR, summary)
            footer = _end_footer(summary)
            outcome = summary["outcome"]
            recap = str(outcome.get("recap") or "")
            log.log(
                logging.WARNING
                if outcome["sentinel"] in {"FAIL", "STUCK"} or outcome["crashed"]
                else logging.INFO,
                "%s%s",
                footer,
                f"\n{recap}" if recap else "",
                extra={
                    "console_message": session_footer(summary),
                    "console": True,
                    "event": "session.completed",
                    "session_id": self.session_id,
                    "status": outcome["sentinel"]
                    or ("CRASHED" if outcome["crashed"] else "STOPPED"),
                    "duration_ms": round(summary["duration_s"] * 1000),
                    "turn_count": summary["turns"],
                    "tool_count": sum(summary["tool_calls"].values()),
                    "input_tokens": summary["usage"]["input_tokens"],
                    "output_tokens": summary["usage"]["output_tokens"],
                    "cache_hit_pct": summary["usage"]["cache_hit_pct"],
                },
            )
        finally:
            # Keep diagnostic capture alive for the other files' close errors.
            try:
                for f in (self._events, self._notes):
                    try:
                        if f is not None and not f.closed:
                            f.close()
                    except OSError:
                        log.debug("session artifact close failed", exc_info=True)
            finally:
                self._sidecars.close()

    def _write_event(self, event: Mapping[str, object]) -> bool:
        """Append the structured event to events.jsonl. A `tool_result`'s
        blocks become what the runtime saw: its text whole and its
        frames written to `images/` now — a walk's turns send no
        request, and by the first model turn the older screens are
        compacted away, so the wire log alone would lose them. Return False
        if any image could not be filed or the event could not be flushed."""
        obj: dict[str, Any] = {"t": iso_now(), **event}
        persisted = True
        if "image" in obj:
            # Optional exact input attachment, independent of event type.
            # Replace inline bytes even when persistence fails.
            attachment = obj.pop("image")
            image: dict[str, str | None] = {"path": None, "sha256": None}
            obj["image"] = image
            try:
                raw = base64.b64decode(attachment["data_b64"], validate=True)
                image["sha256"] = sha256(raw).hexdigest()
                image["path"] = (
                    self._images.put(
                        int(obj.get("turn", -1)),
                        attachment["media_type"],
                        attachment["data_b64"],
                    )
                    or None
                )
                persisted = image["path"] is not None
            except (KeyError, OSError, TypeError, ValueError):
                persisted = False
                log.warning("event image could not be saved")
        if event.get("event") == "tool_result" and "blocks" in obj:
            text, images, images_saved = self._view(
                obj.pop("blocks"), int(obj.get("turn", -1))
            )
            persisted = persisted and images_saved
            obj["text"] = text
            if images:
                obj["images"] = images
        try:
            line = json.dumps(obj, default=repr)
            self._events.write(line + "\n")
            self._events.flush()
        except (OSError, TypeError, ValueError):
            log.warning("events.jsonl write failed", exc_info=True)
            return False
        return persisted

    def _view(self, content: object, turn: int) -> tuple[str, list[str], bool]:
        """A result's text whole, and its frames' session-relative paths
        (filed on first sight). `content` is the `ToolResultMessage`
        shape: a bare string, or the engine's content blocks."""
        if isinstance(content, str):
            return content, [], True
        texts: list[str] = []
        images: list[str] = []
        for b in content if isinstance(content, list) else []:
            if isinstance(b, TextBlock):
                texts.append(b.text)
            elif isinstance(b, ImageBlock):
                try:
                    images.append(self._images.put(turn, b.media_type, b.data_b64))
                except (OSError, TypeError, ValueError):
                    log.warning("event image could not be saved")
                    images.append("")
        return "\n".join(texts), [p for p in images if p], all(images)


# ---------- session summary (derived from the event stream) ----------


# Corrective events: the engine rejected a turn and re-asked. Grouped so
# summary.errors.correctives counts every rejection kind uniformly.
_CORRECTIVE_EVENTS = frozenset(
    {
        "bad_turn_shape",
        "checkpoint_corrective",
        "stuck_reflection",
        "pitfall_checkpoint",
        "memory_cue_checkpoint",
    }
)
# Events that mirror a `session.stuck_events += 1` in policy.py — keep in
# sync with those increment sites.
_STUCK_EVENTS = frozenset({"stuck_warning", "tool_blocked_stuck"})
_BLOCKED_KEYS = {
    "tool_blocked_no_plan": "blocked_plan",
    "tool_blocked_layout": "blocked_layout",
    "tool_blocked_stuck": "blocked_stuck",
}
# Every event that marks something going wrong, with its words for a
# reader — what the session viewer flags and says; the sets above stay
# the summary's buckets. A new warning event is added here once.
WARNING_WORDS: dict[str, str] = {
    "bad_turn_shape": "The model's turn was malformed — a corrective was sent",
    "checkpoint_corrective": "The model skipped a checkpoint — a corrective was sent",
    "stuck_reflection": "The model was asked to reflect on being stuck",
    "pitfall_checkpoint": "The model was asked to save lessons before closing",
    "memory_cue_checkpoint": "A memory cue was pointed out to the model",
    "stuck_warning": "The loop detector warned",
    "tool_blocked_no_plan": "A tool call was blocked: no plan yet",
    "tool_blocked_layout": "A tool call was blocked: layout guard",
    "tool_blocked_stuck": "A tool call was blocked: stuck guard",
    "tool_blocked_expired": "A proposal expired before the tool could start",
    "tool_blocked_closed": "A tool call was blocked: the session already closed",
    "tool_blocked_burned_macro": "A tool call was blocked: this macro already failed",
    "tool_error": "A tool failed",
    "tool_invalid_args": "A tool was called with invalid arguments",
    "tool_unknown": "An unknown tool was called",
    "provider_failed": "The model call failed",
    "crashed": "The session crashed",
    "budget_exhausted": "The session's time budget ran out",
    "finish_length_warning": "The reply was cut short at the length limit",
}
WARNING_EVENTS = frozenset(WARNING_WORDS)
assert _CORRECTIVE_EVENTS | _STUCK_EVENTS | frozenset(_BLOCKED_KEYS) <= WARNING_EVENTS


def fold_usage(
    by_model: Mapping[str, Counter[str]], event: Mapping[str, object]
) -> None:
    """Fold one chat `usage` event into the session summary's model counters.

    Offline chat and native-decision accounting lives in `accounting.py`.
    """
    per = by_model[str(event.get("model") or "?")]
    per["calls"] += 1
    if event.get("error"):
        per["failed"] += 1
    for key in USAGE_BUCKETS:
        per[key] += event_count(event.get(key))


class _Summary:
    """Accumulates session metrics from the events flowing through
    `Trace.write` — zero extra plumbing in the engine; everything in
    summary.json is derivable from the stream. Selected proposals count
    turns; provider `usage` events count chat calls, timing and tokens.
    Native decision attempts and timing remain separate."""

    def __init__(self, sid: str) -> None:
        self.sid = sid
        self.started_at = iso_now()
        self._start_mono = time.monotonic()
        self.model_ref = ""
        self.prompt_hash = ""
        self.triggers: list[dict[str, object]] = []
        self.sentinel: str | None = None
        self.recap = ""
        self.crashed = False
        self.max_turn = -1
        self.provider_calls = 0
        self.conductor_turns = 0
        self.plugin_turns = 0
        self.micro_calls = 0
        self.decision_calls = 0
        self.decision_time_ms = 0
        self.provider_time_ms = 0
        self.tool_time_ms = 0
        self.verdicts: Counter[str] = Counter()
        # Every walk's terminal moment, in order (the boot's hand-on, then
        # the playbook's end) — the session's playbook story in the summary.
        self.walks: list[dict[str, object]] = []
        # Chat buckets and call counts per model, including scoped playbook
        # calls. Native decision usage stays in its own attempt events.
        self.by_model: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.tool_calls: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.stuck_events = 0
        self.env: dict[str, object] = {}

    def observe(self, event: Mapping[str, Any]) -> None:
        name = event.get("event", "")
        turn = event.get("turn")
        if isinstance(turn, int) and turn > self.max_turn:
            self.max_turn = turn
        if name == "env":
            self.env = {k: v for k, v in event.items() if k != "event"}
        elif name == "wake":
            self.model_ref = event.get("model_ref") or ""
            self.triggers = event.get("triggers") or []
        elif name == "prefix_pinned":
            self.prompt_hash = event.get("hash") or ""
        elif name == "response":
            if event.get("presentation") in {"plugin", "playbook"}:
                if event.get("presentation") == "playbook":
                    self.conductor_turns += 1
                else:
                    self.plugin_turns += 1
        elif name == "micro_call":
            # A decision on the conductor's side channel: counted apart
            # from turn-loop calls; its tokens arrive as a `usage` event
            # like every other model call's.
            self.micro_calls += 1
        elif name == "decision_call":
            # Native decision accounting stays in its own attempt event,
            # including unknown counts; never fold it as chat usage.
            self.decision_calls += 1
            self.decision_time_ms += event_count(event.get("elapsed_ms"))
        elif name == "walk":
            self.walks.append(
                {k: v for k, v in event.items() if k not in ("event", "t")}
            )
        elif name == "usage":
            # One event type carries chat tokens (turn, micro and curate).
            # Native decision usage is accounted separately.
            fold_usage(self.by_model, event)
            if event.get("call") == USAGE_CALL_TURN:
                self.provider_calls += 1
                self.provider_time_ms += event_count(event.get("elapsed_ms"))
        elif name == "tool_result":
            self.tool_calls[event.get("name") or "?"] += 1
            self.tool_time_ms += event_count(event.get("elapsed_ms"))
            if "changed" in event:
                # Three buckets, deliberately: absent (text tool) is not
                # counted at all — null means "camera couldn't decide",
                # which a miss-rate denominator must keep apart.
                c = event["changed"]
                key = (
                    "changed"
                    if c is True
                    else "unchanged"
                    if c is False
                    else "no_verdict"
                )
                self.verdicts[key] += 1
        elif name in _BLOCKED_KEYS:
            self.errors[_BLOCKED_KEYS[name]] += 1
        elif name == "tool_invalid_args":
            self.errors["invalid_args"] += 1
        elif name == "tool_unknown":
            self.errors["unknown_tool"] += 1
        elif name == "tool_error":
            self.errors["tool_errors"] += 1
            self.tool_time_ms += event_count(event.get("elapsed_ms"))
        elif name == "provider_failed":
            self.errors["provider_failures"] += 1
        elif name == "done":
            self.sentinel = event.get("sentinel")
            self.recap = event.get("recap") or ""
        elif name == "crashed":
            self.crashed = True
        if name in _CORRECTIVE_EVENTS:
            self.errors["correctives"] += 1
        if name in _STUCK_EVENTS:
            self.stuck_events += 1

    def _total(self, bucket: str) -> int:
        return sum(c[bucket] for c in self.by_model.values())

    def finalize(self, *, images: int) -> SessionSummary:
        return build_summary(
            sid=self.sid,
            started_at=self.started_at,
            duration_s=time.monotonic() - self._start_mono,
            model_ref=self.model_ref,
            prompt_hash=self.prompt_hash,
            triggers=self.triggers,
            sentinel=self.sentinel,
            recap=self.recap,
            crashed=self.crashed,
            turns=self.max_turn + 1,
            provider_calls=self.provider_calls,
            conductor_turns=self.conductor_turns,
            plugin_turns=self.plugin_turns,
            micro_calls=self.micro_calls,
            decision_calls=self.decision_calls,
            decision_time_ms=self.decision_time_ms,
            provider_time_ms=self.provider_time_ms,
            input_tokens=self._total("input"),
            new_tokens=self._total("input_new"),
            output_tokens=self._total("output"),
            cache_read_tokens=self._total("cache_read"),
            cache_creation_tokens=self._total("cache_write"),
            by_model=self.by_model,
            tool_calls=self.tool_calls,
            tool_time_ms=self.tool_time_ms,
            verdicts=self.verdicts,
            walks=self.walks or None,
            errors=self.errors,
            stuck_events=self.stuck_events,
            images=images,
            env=self.env,
        )


def _count_images(sid: str) -> int:
    try:
        return sum(1 for _ in (store._session_dir(sid) / "images").glob("*"))
    except OSError:
        return 0
