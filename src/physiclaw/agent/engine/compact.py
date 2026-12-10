"""Compact conversation history before subsequent model requests.

The newest screen keeps its image and full element listing. Older screens retain
action outcomes and labels. Whole-turn compaction also preserves note summaries and
successful memory and skill reads.
"""

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import replace

from physiclaw.agent.engine import memory
from physiclaw.agent.llm.context_policy import CollapsePolicy
from physiclaw.common.listing import is_header, parse_row
from physiclaw.contract.dto import (
    AssistantMessage,
    ContentBlock,
    ImageBlock,
    Message,
    OutputResultMessage,
    TextBlock,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)

log = logging.getLogger(__name__)


def omit_repeated_scratchpads(messages: Iterable[Message]) -> list[Message]:
    """Omit consecutive unchanged scratchpad writes from outgoing history.

    Preserve explicit clears and provider-native replay blocks. Copy changed
    calls/messages so persisted history stays intact and appending a turn keeps
    the preceding projected prefix stable.
    """
    previous: str | None = None
    out: list[Message] = []
    for message in messages:
        if isinstance(message, AssistantMessage):
            if message.vendor_extra:
                # Native replay blocks are authoritative over normalized calls.
                previous = None
                out.append(message)
                continue
            calls = []
            for call in message.tool_calls:
                value = (
                    call.arguments.get("scratchpad")
                    if isinstance(call.arguments, dict)
                    else None
                )
                if call.name == "note" and isinstance(value, str):
                    if value.strip() and value == previous:
                        arguments = call.arguments.copy()
                        del arguments["scratchpad"]
                        call = replace(call, arguments=arguments)
                    previous = value
                calls.append(call)
            if calls != message.tool_calls:
                message = replace(message, tool_calls=calls)
        out.append(message)
    return out


# Human-readable lead-in for the stubbed content. Operators reading raw
# logs see `(superseded peek)` / `(superseded tap)` and immediately know
# what happened. Cache-marker code does NOT parse this — providers find
# stubs via the `is_superseded` flag on `ToolResultMessage`.
STUB_PREFIX = "(superseded "
# Suffix on the marker line — reminds the model this view was reduced to
# on-screen labels only, in their original order, so it doesn't mistake a
# bare label list for the current screen or try to re-tap a vanished bbox.
STUB_NOTE = " — labels only, in order"


# ---------- summary collapse (turn-age pruning) ----------

# Reserve messages[2:5] for the summary, memory, and skills. Preserve the
# arguments and text of successful loads so later turns can reuse them.
SUMMARY_HEADER = "[earlier turns]"
SUMMARY_INITIAL = f"{SUMMARY_HEADER}\n(none yet)"

MEMORY_HEADER = "[memory loads]"
MEMORY_INITIAL = f"{MEMORY_HEADER}\n(none yet)"

SKILLS_HEADER = "[loaded skills]"
SKILLS_INITIAL = f"{SKILLS_HEADER}\n(none yet)"

MEMORY_TOOL_NAMES = frozenset({"read_memory", "read_logs"})
SKILL_TOOL_NAMES = frozenset({"Skill"})

_FIRST_TURN_INDEX = 5


def new_summary_placeholder() -> UserMessage:
    """Return the initial message reserved for summaries of older turns."""
    return UserMessage(content=SUMMARY_INITIAL)


def new_memory_placeholder() -> UserMessage:
    """Return the memory slot seeded with recent log entries, or its empty placeholder."""
    log_text = memory.load_recent_entries(memory.BOOTSTRAP_LOG_ENTRIES)
    if not log_text:
        return UserMessage(content=MEMORY_INITIAL)
    entry = _format_artifact_text(
        "read_logs",
        {"entries": memory.BOOTSTRAP_LOG_ENTRIES},
        log_text,
    )
    return UserMessage(content=_render_slot(MEMORY_HEADER, [entry], sep="\n\n"))


def new_skills_placeholder() -> UserMessage:
    """Return the initial message reserved for skill text carried across compaction."""
    return UserMessage(content=SKILLS_INITIAL)


def _trigger_threshold(
    messages: Sequence[Message], *, policy: CollapsePolicy, collapsed_once: bool
) -> int | None:
    """Return the turn threshold for the next collapse, or None if its slots are
    missing.

    Use the caller's collapse history because a previous fold can preserve memory
    or skills without producing a summary.
    """
    if (
        len(messages) < _FIRST_TURN_INDEX
        or not isinstance(messages[2], UserMessage)
        or not isinstance(messages[3], UserMessage)
        or not isinstance(messages[4], UserMessage)
    ):
        return None
    return policy.keep + policy.interval if collapsed_once else policy.first_at


def collapse_pending(
    messages: list[Message],
    *,
    policy: CollapsePolicy,
    collapsed_once: bool,
) -> bool:
    """Return whether completing the upcoming turn would reach the collapse threshold.

    Missing compaction slots disable the checkpoint.
    """
    threshold = _trigger_threshold(
        messages, policy=policy, collapsed_once=collapsed_once
    )
    if threshold is None:
        return False
    turns = sum(isinstance(m, AssistantMessage) for m in messages)
    return turns + 1 >= threshold


def inject_checkpoint_tail(messages: list[Message], *, keep: int) -> list[Message]:
    """Return a new message list ending with a request to save context before
    compaction.
    """
    return messages + [
        UserMessage(
            content=(
                f"⚠ Context compresses after this turn: turns older than the "
                f"newest {keep} retain turn summaries, loaded skills, and "
                "memory/log reads; their screens and other results are removed. "
                "This turn REQUIRES an updated `scratchpad`: replace its full "
                "text with the facts, exact values, and unresolved issues still "
                "needed. Scratchpad and plan survive in full."
            )
        )
    ]


def collapse_old_turns(
    messages: list[Message],
    *,
    policy: CollapsePolicy,
    collapsed_once: bool,
) -> bool:
    """Fold older turns in place and return whether the history changed.

    Keep the newest policy.keep turns intact, with their tool results. Store
    earlier note summaries, successful memory and log reads, and loaded skill text
    in the reserved slots. Repeated reads are retained.

    The first fold is due at policy.first_at turns. After a successful fold, pass
    collapsed_once=True to use policy.keep + policy.interval. Missing slots, too
    few turns, or nothing to preserve leave the history unchanged.
    """
    threshold = _trigger_threshold(
        messages, policy=policy, collapsed_once=collapsed_once
    )
    if threshold is None:
        log.warning(
            "collapse_old_turns: missing summary/memory/skill slots",
            extra={
                "console_message": "Conversation could not be compacted — the next model call may use more tokens"
            },
        )
        return False

    turn_starts = [i for i, m in enumerate(messages) if isinstance(m, AssistantMessage)]
    if len(turn_starts) < threshold:
        return False

    cut = turn_starts[-policy.keep]

    # Preserve earlier loads across repeated collapses.
    summary_lines = _carry_items(messages[2].content, SUMMARY_HEADER, sep="\n")
    memory_entries = _carry_items(messages[3].content, MEMORY_HEADER, sep="\n\n")
    skill_entries = _carry_items(messages[4].content, SKILLS_HEADER, sep="\n\n")

    # Cutting at a turn boundary keeps each call and its result together.
    result_by_id: dict[str, ToolResultMessage] = {
        m.tool_call_id: m
        for m in messages[_FIRST_TURN_INDEX:cut]
        if isinstance(m, ToolResultMessage)
    }

    for result in messages[_FIRST_TURN_INDEX:cut]:
        if not isinstance(result, (ToolResultMessage, OutputResultMessage)):
            continue
        result_by_id.update(
            {child.tool_call_id: child for child in result.context_results}
        )

    for i in range(_FIRST_TURN_INDEX, cut):
        m = messages[i]
        if not isinstance(m, AssistantMessage):
            continue
        for tc in m.context_calls or m.tool_calls:
            if tc.name == "note":
                # Rejected calls can still contain a valid summary. Never coerce
                # malformed values into permanent history.
                summary = (
                    tc.arguments.get("summary")
                    if isinstance(tc.arguments, dict)
                    else None
                )
                if isinstance(summary, str):
                    summary = summary.replace("\n", " ").strip()
                    if summary:
                        summary_lines.append(f"- {summary}")
            elif tc.name in MEMORY_TOOL_NAMES:
                entry = _format_artifact(tc, result_by_id.get(tc.id))
                if entry:
                    memory_entries.append(entry)
            elif tc.name in SKILL_TOOL_NAMES:
                entry = _format_artifact(tc, result_by_id.get(tc.id))
                if entry:
                    skill_entries.append(entry)

    if not (summary_lines or memory_entries or skill_entries):
        return False  # nothing salvageable; leave bytes in place

    messages[2:cut] = [
        UserMessage(content=_render_slot(SUMMARY_HEADER, summary_lines, sep="\n")),
        UserMessage(content=_render_slot(MEMORY_HEADER, memory_entries, sep="\n\n")),
        UserMessage(content=_render_slot(SKILLS_HEADER, skill_entries, sep="\n\n")),
    ]
    return True


def _carry_items(
    existing: str | list[ContentBlock], header: str, *, sep: str
) -> list[str]:
    """Pull `sep`-separated items out of an existing slot body. Used
    to round-trip a slot's content across consecutive collapses so
    the running history stays continuous."""
    if not isinstance(existing, str) or not existing.startswith(header):
        return []
    body = existing.removeprefix(header).lstrip()
    if not body or body == "(none yet)":
        return []
    return [item for item in body.split(sep) if item]


def _render_slot(header: str, items: list[str], *, sep: str) -> str:
    body = sep.join(items) if items else "(none yet)"
    return f"{header}\n{body}"


def _format_artifact(tc: ToolCall, result: ToolResultMessage | None) -> str:
    """Format one (tool_call, tool_result) pair as a slot entry. Skips
    error results and non-string content (image-bearing tool_results
    aren't memory/skill loads anyway)."""
    if result is None or result.is_error:
        return ""
    if not isinstance(result.content, str):
        return ""
    return _format_artifact_text(tc.name, tc.arguments, result.content)


def _format_artifact_text(name: str, arguments: dict[str, object], content: str) -> str:
    """Render the slot-entry text for a (tool_name, args, result) triple.
    Shared by real artifact harvesting and synthetic bootstrap entries
    so both surfaces produce identical formatting."""
    args_str = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return f"{name}({args_str}) →\n{content}"


def _content_to_text(content: str | list[ContentBlock]) -> str:
    """Extract plain text or join every text block in multipart content."""
    if isinstance(content, str):
        return content
    return "\n".join(block.text for block in content if isinstance(block, TextBlock))


def _has_image(content: str | list[ContentBlock]) -> bool:
    """Return whether the message content includes an image block."""
    if isinstance(content, str):
        return False
    return any(isinstance(b, ImageBlock) for b in content)


def _stub_body(text: str) -> str:
    """Return action text and element labels from a superseded screen.

    Preserve non-listing lines, including verdicts and warnings. Drop the listing
    header and rows without labels.
    """
    pre: list[str] = []
    labels: list[str] = []
    for line in text.splitlines():
        if is_header(line):
            continue
        el = parse_row(line)
        if el is None:
            pre.append(line)
        elif el.label:
            labels.append(el.label)
    pre_s = "\n".join(pre).strip()
    lbl_s = "\n".join(labels).strip()
    if pre_s and lbl_s:
        return f"{pre_s}\n\n{lbl_s}"
    return pre_s or lbl_s


def drop_stale_screens(messages: list[Message]) -> None:
    """Replace earlier screen images and listings with text summaries in place.

    User observations and tool or output results all count as screens when they
    contain an image. The newest stays intact. Earlier results are marked as
    superseded so providers can locate the cache boundary.
    """
    view_indices = [
        i
        for i, m in enumerate(messages)
        if isinstance(m, (ToolResultMessage, OutputResultMessage, UserMessage))
        and _has_image(m.content)
    ]
    if len(view_indices) <= 1:
        return

    name_by_id = {
        tc.id: tc.name
        for m in messages
        if isinstance(m, AssistantMessage)
        for tc in m.tool_calls
        if tc.id
    }

    for i in view_indices[:-1]:
        tr = messages[i]
        assert isinstance(tr, (ToolResultMessage, OutputResultMessage, UserMessage))
        if isinstance(tr, UserMessage):
            messages[i] = UserMessage(
                content=f"{STUB_PREFIX}observation){STUB_NOTE}\n{_stub_body(_content_to_text(tr.content))}"
            )
            continue
        name = (
            name_by_id.get(tr.tool_call_id, "view")
            if isinstance(tr, ToolResultMessage)
            else "view"
        )
        body = _stub_body(_content_to_text(tr.content))
        head = f"{STUB_PREFIX}{name}){STUB_NOTE}"
        messages[i] = replace(
            tr,
            content=f"{head}\n{body}" if body else head,
            is_superseded=True,
        )
