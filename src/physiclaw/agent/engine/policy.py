"""Policies for assistant turns, tool calls, and result handling.

Turn gates can reject a proposed turn. Dispatch guards can block individual
calls before or after argument validation. Result observers can add advice to a
tool result.

Each session gets a fresh policy set from default_policies(). Order matters
within each phase. The first rejection wins, and keyboard state must update
before the stuck guard records a result.
"""

import logging
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from physiclaw.agent import layout, trace
from physiclaw.agent.engine import (
    memory,
    pitfalls,
    scratchpad,
    trajectory,
)
from physiclaw.common.config import CONFIG
from physiclaw.common.gesture_vocab import (
    NAV_TOOLS,
    PRESS_TOOLS,
    RUN_MACRO,
    SEQUENCE,
    SWIPE,
    UNLOCK_PHONE,
)
from physiclaw.contract.dto import AssistantMessage, ToolCall

if TYPE_CHECKING:
    from physiclaw.agent.engine.session import Session

log = logging.getLogger(__name__)


# ---------- interception results ----------


@dataclass(frozen=True)
class Rejection:
    """A TurnGate verdict: pop the assistant turn, inject `corrective`,
    re-run the turn. `event` must stay stable — the session summary counts
    rejection kinds by trace event name (see trace.trace._CORRECTIVE_EVENTS)."""

    corrective: str
    event: str
    log_msg: str
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Block:
    """A DispatchGuard verdict: refuse the call pre-actuation and pair it
    with an error ToolResult carrying `content`. `event` names the trace
    event (trace maps tool_blocked_* into per-kind summary counters)."""

    content: str
    event: str
    log_msg: str


@dataclass(frozen=True)
class Advisory:
    """A ResultObserver verdict: append `text` to the tool result and
    emit `event` to the trace."""

    text: str
    event: str = "stuck_warning"


# ---------- policy shapes ----------


class TurnGate:
    """May reject a well-formed turn; owns its own one-shot state."""

    def observe_turn(self, session: "Session", asst: AssistantMessage) -> None:
        """Called once per well-formed turn, before `check` — for gates
        that accumulate evidence across turns (e.g. memory cues)."""

    def check(
        self,
        session: "Session",
        asst: AssistantMessage,
        called: Collection[str],
        *,
        turn: int,
        compaction_imminent: bool,
    ) -> Rejection | None:
        return None

    def on_turn_complete(self) -> None:
        """Called after a turn dispatches cleanly — for gates whose
        one-shot state renews per event (not per session)."""


class DispatchGuard:
    """May block one tool call before it executes.

    `PRE_VALIDATION` guards run before the unknown-tool / JSONSchema
    checks (a gated call must be told to fix the *plan*, not its
    arguments); the rest run after, so they see validated arguments.
    """

    PRE_VALIDATION = False

    def check(self, session: "Session", call: ToolCall, *, turn: int) -> Block | None:
        return None


class ResultObserver:
    """Sees each executed call's outcome; may return an advisory line.

    `changed` is the parsed screen-change verdict (None = couldn't judge
    or not a gesture); `failed` marks a call whose execution raised.
    """

    def observe(
        self,
        session: "Session",
        call: ToolCall,
        *,
        changed: bool | None,
        failed: bool,
    ) -> Advisory | None:
        return None


# ---------- turn gates ----------


# Pre-compression checkpoint corrective. Mirrors the ⚠ tail the rejected
# turn already saw; names the exact re-issue shape.
_CHECKPOINT_CORRECTIVE = (
    "Rejected — context compresses after this turn: older turns keep "
    "only their turn summaries (scratchpad and plan survive in full). "
    "Re-issue the SAME turn with both `summary` and "
    "`scratchpad` — both strings. Rewrite the scratchpad with the facts and "
    "values collected, the current situation, and what remains. "
    f"Use nonblank text of at most {scratchpad.MAX_CHARS} characters."
)


class CompactionCheckpoint(TurnGate):
    """Pre-compression checkpoint: when this turn's completion will collapse
    old turns to their note-summary lines, require the scratchpad write-down
    while the folding turns are still readable. One retry per collapse event,
    then fail open — losing detail beats stalling. A turn that closes the
    session skips it (nothing left to preserve)."""

    def __init__(self) -> None:
        self._retried = False

    def check(
        self,
        session: "Session",
        asst: AssistantMessage,
        called: Collection[str],
        *,
        turn: int,
        compaction_imminent: bool,
    ) -> Rejection | None:
        if not compaction_imminent or self._retried or "end_session" in called:
            return None
        note_args = next(
            (tc.arguments for tc in asst.tool_calls if tc.name == "note"),
            None,
        )
        sp = note_args.get("scratchpad") if isinstance(note_args, dict) else None
        # Gates run before argument validation. A missing/invalid summary
        # rejects the whole note, and an oversize scratchpad cannot be saved.
        if (
            isinstance(note_args, dict)
            and isinstance(note_args.get("summary"), str)
            and isinstance(sp, str)
            and len(sp) <= scratchpad.MAX_CHARS
            and sp.strip()
        ):
            return None
        self._retried = True
        return Rejection(
            corrective=_CHECKPOINT_CORRECTIVE,
            event="checkpoint_corrective",
            log_msg="checkpoint note cannot save scratchpad — corrective",
        )

    def on_turn_complete(self) -> None:
        # A completed turn closes any collapse event that was pending on it —
        # the NEXT pending collapse gets a fresh corrective. Reset here (not
        # on "not pending") because with a small interval every turn can be
        # pending, which would otherwise burn the single retry on the first
        # event forever.
        self._retried = False


# Phone gestures — the calls StuckReflection treats as "still pressing".
# swipe/sequence extend the press family: a stuck step continued by a
# scroll or a batched run is the same loop, and run_macro is that batch
# under a local tool's name — a stuck step worked by macro is still stuck.
_GESTURES = PRESS_TOOLS | {SWIPE, SEQUENCE, RUN_MACRO}


class StuckReflection(TurnGate):
    """Request a revised plan when the active step has run too long and another
    gesture is proposed.

    Only one gesture turn is rejected for the same active step. Turns that update
    the plan or close the session can proceed.
    """

    def __init__(self, *, urgent: int) -> None:
        self._urgent = urgent
        self._rejected_step: str | None = None

    def check(
        self,
        session: "Session",
        asst: AssistantMessage,
        called: Collection[str],
        *,
        turn: int,
        compaction_imminent: bool,
    ) -> Rejection | None:
        p = session.plan
        if p.step_turns < self._urgent:
            return None
        step = p.current_step()  # None on an undrafted plan — seed step is pending
        if (
            step is None
            or step == self._rejected_step
            or not any(c in _GESTURES for c in called)
        ):
            return None
        self._rejected_step = step
        shown = trace.brief(step)
        return Rejection(
            corrective=(
                f"Rejected — step ▸ {shown!r} has run {p.step_turns} turns "
                "with no tick; another gesture continues the loop. Re-issue "
                "with update_progress as the action: split the step or insert a "
                "recovery step — change METHOD, not coordinates. Truly "
                "blocked → message the user + close WAIT, or "
                "end_session(STUCK) (CONVENTION § Stuck)."
            ),
            event="stuck_reflection",
            log_msg=f"step stuck {p.step_turns} turns — forced re-plan",
            extra={"step": shown, "step_turns": p.step_turns},
        )


class PitfallCheckpoint(TurnGate):
    """Opt-in reflection before a long DONE. The agent may add no lessons.
    One forced retry, then fail open."""

    def __init__(self) -> None:
        self._retried = False

    def check(
        self,
        session: "Session",
        asst: AssistantMessage,
        called: Collection[str],
        *,
        turn: int,
        compaction_imminent: bool,
    ) -> Rejection | None:
        if "end_session" not in called or session.added_pitfalls or self._retried:
            return None
        end_status = next(
            (
                tc.arguments.get("status", "")
                for tc in asst.tool_calls
                if tc.name == "end_session" and isinstance(tc.arguments, dict)
            ),
            "",
        )
        do_capture, seed = pitfalls.should_capture(end_status, turn, session)
        if not do_capture:
            return None
        self._retried = True
        # Capture the closing turn's state too — this turn rejects before
        # the post-dispatch record, so record here (dedups) so a plan that
        # never completed a turn still reaches the trajectory.
        trajectory.record(session, turn)
        return Rejection(
            corrective=pitfalls.corrective(seed, trajectory.render(session)),
            event="pitfall_checkpoint",
            log_msg=f"pre-close pitfalls checkpoint ({seed})",
            extra={"seed": seed},
        )


class MemoryCueCheckpoint(TurnGate):
    """Memory-cue gate, both halves of the concern in one place:
    `observe_turn` accumulates distinct "remember this" / "记住" cues from
    each turn's own note / scratchpad / plan text (scanned every turn, not
    just at close, so a durable fact survives even after compaction folds
    the turn away); `check` forces one `save_memory` nudge at close when
    cues accumulated but nothing was saved. One retry, then fail open."""

    # Cap on accumulated cue snippets — the first N distinct cues win by
    # append-order.
    MAX_CUES = 5

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self._retried = False

    def observe_turn(self, session: "Session", asst: AssistantMessage) -> None:
        if not (self._enabled and len(session.memory_cues) < self.MAX_CUES):
            return
        for snip in memory.scan_cues(_cue_text(asst)):
            if snip not in session.memory_cues:
                session.memory_cues.append(snip)
        del session.memory_cues[self.MAX_CUES :]

    def check(
        self,
        session: "Session",
        asst: AssistantMessage,
        called: Collection[str],
        *,
        turn: int,
        compaction_imminent: bool,
    ) -> Rejection | None:
        if (
            "end_session" not in called
            or not session.memory_cues
            or session.saved_memory
            or self._retried
        ):
            return None
        self._retried = True
        return Rejection(
            corrective=memory.cue_corrective(session.memory_cues),
            event="memory_cue_checkpoint",
            log_msg=(
                f"pre-close memory-cue checkpoint ({len(session.memory_cues)} cue(s))"
            ),
            extra={"cues": list(session.memory_cues)},
        )


def _cue_text(asst: AssistantMessage) -> str:
    """The turn's own text worth scanning for memory cues: the `note`
    summary + scratchpad, plus any `update_progress` plan text. These are
    exactly the fields that survive compaction, so a cue banked here isn't
    lost when the turn folds away."""
    # Observation precedes dispatch validation; malformed fields must reach
    # the model as tool errors rather than crashing this advisory scan.
    parts: list[object] = []
    for tc in asst.tool_calls:
        args = tc.arguments if isinstance(tc.arguments, dict) else {}
        if tc.name == "note":
            parts.extend((args.get("summary"), args.get("scratchpad")))
        elif tc.name == "update_progress":
            parts.extend((args.get("user_said"), args.get("understanding")))
            steps = args.get("steps")
            if isinstance(steps, list):
                parts.extend(s.get("content") for s in steps if isinstance(s, dict))
    return "\n".join(p for p in parts if isinstance(p, str) and p)


# ---------- dispatch guards ----------


# Tools that still run while the plan gate is closed: `note` is the
# mandatory turn shape, `update_progress` is the way out, `end_session`
# lets a legitimately plan-less wake (idle check-in) close instead of
# being trapped.
PLAN_GATE_EXEMPT = frozenset({"note", "update_progress", "end_session"})


class PlanGate(DispatchGuard):
    """Drafting the plan is mandatory: past `required_after` MODEL turns
    with no plan drafted, every tool is blocked except the way out. Keyed
    on `session.model_turns` — the count of provider-produced turns, so
    conductor-synthesized turns never advance the meter (a playbook
    prefix must not leave the model instantly overdue) and it can't be
    dodged (unlike `turns_since_update`, which any update_progress call
    resets); off during first-run setup, whose screen-layout flow
    legitimately runs many plan-less turns."""

    # Fires before schema lookup / validation — a gated call must be told
    # to draft the plan, not to fix its arguments.
    PRE_VALIDATION = True

    def __init__(self, *, layout_incomplete: bool, required_after: int) -> None:
        self._layout_incomplete = layout_incomplete
        self._required_after = required_after

    def overdue(self, session: "Session") -> bool:
        return (
            not self._layout_incomplete
            and session.model_turns > self._required_after
            and not session.plan.is_drafted()
        )

    def check(self, session: "Session", call: ToolCall, *, turn: int) -> Block | None:
        if call.name in PLAN_GATE_EXEMPT or not self.overdue(session):
            return None
        return Block(
            content=(
                f"BLOCKED — not executed: turn {turn} and no plan drafted. "
                "Call update_progress NOW (CONVENTION § The plan). Read the IM "
                "already? user_said verbatim + the full step list through "
                "end_session. Still navigating to it? Draft the steps you know "
                "(open app → read IM → re-plan) — steps alone open the gate; "
                "fill user_said once read. Until then only "
                "update_progress / end_session run."
            ),
            event="tool_blocked_no_plan",
            log_msg=f"blocked by plan gate (no plan by turn {turn})",
        )


class LayoutLint(DispatchGuard):
    """Refuse a gesture that targets a learned box which cannot work in the
    current keyboard state (e.g. long_press on the keyboard-HIDDEN input box
    with the keyboard up presses the keyboard itself, and the stuck guard is
    blind to it — every press "changes" the screen). Sequences carry
    in-batch evidence; the session's KeyboardTracker carries it across calls
    (a raising tap one turn, the wrong long_press the next). Fail-open on
    any internal error."""

    def check(self, session: "Session", call: ToolCall, *, turn: int) -> Block | None:
        if call.name not in (SEQUENCE, "long_press"):
            return None
        try:
            lint = layout.lint_gesture(
                call.name,
                call.arguments,
                keyboard_up=session.kb.state == "up",
            )
        except Exception:
            log.exception("  layout lint failed — skipping")
            return None
        if lint is None:
            return None
        return Block(
            content=lint,
            event="tool_blocked_layout",
            log_msg="blocked by layout lint",
        )


class BurnedMacro(DispatchGuard):
    """Block retries if an aborted macro attempted a gesture.

    Even a failed gesture may have changed the screen. The block applies to
    the called name for the rest of the session, including start_at resumes.
    Input errors and aborts before the first gesture remain retryable.
    """

    def check(self, session: "Session", call: ToolCall, *, turn: int) -> Block | None:
        if call.name != RUN_MACRO:
            return None
        name = (call.arguments.get("name") or "").strip()
        if name not in session.failed_macros:
            return None
        return Block(
            content=(
                f"Rejected — macro {name!r} already aborted this session, so "
                "its rehearsed path no longer matches this screen. Do NOT "
                "retry it (a re-run would replay the steps that already "
                "ran). Finish this stretch with individual gestures."
            ),
            event="tool_blocked_burned_macro",
            log_msg=f"blocked burned macro {name!r}",
        )


class StuckBlock(DispatchGuard):
    """Stuck guard tier 2: refuse a looping call BEFORE actuating —
    exhausted target, repeated action cycle, or identical failing call.
    Models can ignore warnings; they can't ignore an action that doesn't
    execute."""

    def check(self, session: "Session", call: ToolCall, *, turn: int) -> Block | None:
        blocked = session.guard.should_block(call.name, call.arguments)
        if blocked is None:
            return None
        session.stuck_events += 1  # inefficiency signal for the session summary
        return Block(
            content=blocked,
            event="tool_blocked_stuck",
            log_msg="blocked by stuck guard",
        )


# ---------- result observers ----------


# Tools that physically touch the screen — only their failures leave the
# keyboard state unproven. A failed local tool (note, Skill, jobs) says
# nothing about the phone, and demoting belief on it would disarm the
# layout lint mid-typing.
_SCREEN_TOOLS = _GESTURES | NAV_TOOLS | {UNLOCK_PHONE}


class KeyboardBelief(ResultObserver):
    """Update the keyboard estimate for subsequent gesture checks. A failed screen
    action leaves its state unknown.
    """

    def observe(
        self, session: "Session", call: ToolCall, *, changed: bool | None, failed: bool
    ) -> Advisory | None:
        if failed:
            if call.name in _SCREEN_TOOLS:
                session.kb.state = "unknown"
        else:
            session.kb.observe(call.name, call.arguments, changed)
        return None


class StuckRecorder(ResultObserver):
    """Attach a warning when gesture outcomes or repeated failures reach a
    loop-detection threshold.
    """

    def observe(
        self, session: "Session", call: ToolCall, *, changed: bool | None, failed: bool
    ) -> Advisory | None:
        if failed:
            warning = session.guard.record_error(call.name, call.arguments)
        else:
            warning = session.guard.record(call.name, call.arguments, changed)
        if warning is None:
            return None
        session.stuck_events += 1  # inefficiency signal for the session summary
        return Advisory(text=warning)


# ---------- assembly ----------


@dataclass
class Policies:
    turn_gates: list[TurnGate]
    dispatch_guards: list[DispatchGuard]
    result_observers: list[ResultObserver]
    # Guards split by phase once at construction, so dispatch iterates only
    # the relevant slice instead of filtering on PRE_VALIDATION per call.
    pre_validation_guards: tuple[DispatchGuard, ...] = field(init=False)
    post_validation_guards: tuple[DispatchGuard, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.pre_validation_guards = tuple(
            g for g in self.dispatch_guards if g.PRE_VALIDATION
        )
        self.post_validation_guards = tuple(
            g for g in self.dispatch_guards if not g.PRE_VALIDATION
        )


def default_policies(*, layout_incomplete: bool) -> Policies:
    """One session's policy set — also the single place policy config knobs
    are read from CONFIG (constructors take plain values, so unit tests
    never monkeypatch config). Ordering is load-bearing:

    - turn gates: compaction checkpoint first (bank state before anything
      else argues), stuck reflection before the close gates (a stuck close
      turn is still a close), pitfalls before memory cues (both one-shot;
      a rejected close re-enters the list from the top).
    - dispatch guards: plan gate first (and pre-validation), lint before
      the stuck block (a linted call must not feed loop counters).
    - observers: keyboard belief updates before the stuck guard records.
    """
    return Policies(
        turn_gates=[
            CompactionCheckpoint(),
            StuckReflection(urgent=CONFIG.engine.step_stuck_urgent),
            PitfallCheckpoint(),
            MemoryCueCheckpoint(enabled=CONFIG.engine.memory_cue_enabled),
        ],
        dispatch_guards=[
            PlanGate(
                layout_incomplete=layout_incomplete,
                required_after=CONFIG.engine.plan_required_after,
            ),
            LayoutLint(),
            BurnedMacro(),
            StuckBlock(),
        ],
        result_observers=[
            KeyboardBelief(),
            StuckRecorder(),
        ],
    )
