"""Maintain the agent's current plan and render it at the end of each model request.

The plan lives in session state. Rendering it for a request leaves the stored
conversation unchanged.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from physiclaw.common.config import CONFIG
from physiclaw.contract.dto import Message, UserMessage
from physiclaw.contract.turn import (
    COMPLETED,
    IN_PROGRESS,
    PENDING,
    ProgressSnapshot,
    ProgressStep,
)

STATUS_ICON = {PENDING: "- ", IN_PROGRESS: "▸ ", COMPLETED: "✓ "}

DEFAULT_USER_SAID = "(not yet read)"

DEFAULT_UNDERSTANDING = (
    "Unknown — open IM, read the latest message, then call update_progress."
)

DEFAULT_SEED_STEP = "Read the user's IM, then plan the task if needed."


@dataclass
class Step:
    content: str
    status: str = PENDING


# Stay-silent window after a successful update_progress call. A legit
# multi-tap step (e.g. add-to-cart) can run 10-15 tap+peek turns, so a
# tip at turn 8 may fire mid-step — intentional: the tip is advisory,
# not rejecting, and reminding the model to re-check beats missing a
# real forgot-to-flip.
STALE_TICK_AFTER = CONFIG.engine.stale_tick_threshold
# When the plan is still in its default state this long into a wake, it is
# time to draft. Reaching the IM costs ~3 turns of navigation (wake peek →
# open app → open thread), so the default fires at the natural draft turn —
# earlier would nag during legitimate navigation and teach the model to
# ignore ⚠ tips.
DEFAULT_STATE_AFTER = CONFIG.engine.state_decay_turns
# One in_progress step running this long = likely stuck. The engine
# tracks it (the model can't count across compaction — folded turns
# leave nothing to count) and escalates the tip text at each threshold.
STEP_STUCK_WARN = CONFIG.engine.step_stuck_warn
STEP_STUCK_URGENT = CONFIG.engine.step_stuck_urgent
# From this turn the engine's plan gate blocks action tools while the plan
# is undrafted (policy.PlanGate enforces at dispatch; the default-state tip warns).
PLAN_REQUIRED_AFTER = CONFIG.engine.plan_required_after


@dataclass
class Plan:
    user_said: str = DEFAULT_USER_SAID
    understanding: str = DEFAULT_UNDERSTANDING
    steps: list[Step] = field(default_factory=lambda: [Step(DEFAULT_SEED_STEP)])
    turns_since_update: int = 0
    step_turns: int = 0  # turns the current in_progress step has run

    def current_step(self) -> str | None:
        """Return the active step's text, or None. The stuck detector uses this text
        as the step identity, so reordering steps alone does not reset its
        counters.
        """
        for s in self.steps:
            if s.status == IN_PROGRESS:
                return s.content
        return None

    def is_drafted(self) -> bool:
        """Return whether the plan has a nonblank user request or a nonblank step
        beyond the initial placeholder.

        A scheduled wake can have a plan before the agent has read any user
        message.
        """
        if self.user_said != DEFAULT_USER_SAID and self.user_said.strip():
            return True
        # A whitespace-only step can pass a string length check without
        # providing a plan.
        return any(
            s.content.strip() and s.content != DEFAULT_SEED_STEP for s in self.steps
        )

    def tick_turn(self) -> None:
        """Count one turn toward the plan update reminder and the current step's stuck
        warning.
        """
        self.turns_since_update += 1
        self.step_turns += 1

    def update(
        self,
        *,
        user_said: str | None = None,
        understanding: str | None = None,
        steps: Iterable[Mapping[str, str]] | None = None,
    ) -> None:
        if user_said is None and understanding is None and steps is None:
            raise ValueError(
                "update needs at least one of user_said / understanding / steps"
            )
        # A whitespace-only quote would open the plan gate with a blank
        # `user_said` (the schema's minLength counts the spaces).
        if user_said is not None and not user_said.strip():
            raise ValueError("user_said must not be blank")
        # Validate everything before mutating — partial updates on failure
        # leave the plan in a confusing mixed state.
        parsed_steps: list[Step] | None = None
        if steps is not None:
            parsed_steps = [
                Step(content=s["content"], status=s["status"]) for s in steps
            ]
            active = [s for s in parsed_steps if s.status == IN_PROGRESS]
            if len(active) > 1:
                names = ", ".join(repr(s.content) for s in active)
                raise ValueError(
                    f"{len(active)} steps in_progress ({names}); "
                    "at most one step may be in_progress at a time — "
                    "mark the others pending or completed"
                )
        before = self.current_step()
        if user_said is not None:
            self.user_said = user_said.strip()
        if understanding is not None:
            self.understanding = understanding.strip()
        if parsed_steps is not None:
            self.steps = parsed_steps
        if self.current_step() != before:
            self.step_turns = 0
        self.turns_since_update = 0

    def progress(self) -> tuple[int, int]:
        """(completed, total) step counts."""
        return sum(1 for s in self.steps if s.status == COMPLETED), len(self.steps)

    def runtime_snapshot(self) -> ProgressSnapshot | None:
        """Copy declared outputs; keep interpretation, tips and counters private."""
        if not self.is_drafted():
            return None
        try:
            return ProgressSnapshot(
                user_said=None
                if self.user_said == DEFAULT_USER_SAID
                else self.user_said,
                steps=tuple(
                    ProgressStep(step.content, step.status)
                    for step in self.steps
                    if step.content != DEFAULT_SEED_STEP
                ),
            )
        except ValueError:
            # Projection must not add new restrictions to the LLM workflow.
            # An unusable declaration remains unknown to other producers.
            return None

    def render(self) -> str:
        done, total = self.progress()
        step_lines = [f"  {STATUS_ICON[s.status]}{s.content}" for s in self.steps]
        if not step_lines:
            step_lines = ["  (none)"]
        lines = [
            "<plan>",
            f"User said: {self.user_said}",
            f"My understanding: {self.understanding}",
            f"Progress: {done}/{total}",
            "Steps:",
            *step_lines,
        ]
        tip = self._tip()
        if tip:
            lines.append(tip)
        lines.append("</plan>")
        return "\n".join(lines)

    def snapshot(self) -> str:
        """A compact, single-line view of the plan's semantic content for the
        session trajectory (trajectory.record). Excludes the volatile `_tip()`
        and the derivable progress count — so a snapshot changes only when the
        model actually re-plans, not when a turn-counter ticks."""
        steps = "; ".join(f"{STATUS_ICON[s.status]}{s.content}" for s in self.steps)
        return f"{self.understanding} || {steps}"

    def _tip(self) -> str | None:
        """Contextual reminder line appended to render() when a signal
        fires. Silent when the plan is fresh — the model learns to ignore
        messages that always appear. One tip at a time, most urgent
        first: a stuck step matters more than a stale tick."""
        is_default = not self.is_drafted()
        step = self.current_step()
        if not is_default and step is not None:
            # Steps may be up to 200 chars; the tip re-renders every
            # turn once stuck, so quote a bounded prefix.
            shown = step if len(step) <= 80 else step[:79] + "…"
            if self.step_turns >= STEP_STUCK_URGENT:
                return (
                    f"⚠ Step ▸ {shown!r} at {self.step_turns} turns — STOP "
                    "retrying. Report the blocker to the user with options "
                    "and close WAIT (+ create_job the resume), or "
                    "end_session(STUCK)."
                )
            if self.step_turns >= STEP_STUCK_WARN:
                return (
                    f"⚠ Step ▸ {shown!r} has run {self.step_turns} turns "
                    "without progress — check the outcome, then change approach "
                    "or report the blocker."
                )
        if is_default and self.turns_since_update >= DEFAULT_STATE_AFTER:
            return (
                f"⚠ Plan still default after {self.turns_since_update} "
                "turns — read the user's IM and call update_progress. "
                f"After {PLAN_REQUIRED_AFTER} turns with no plan the engine "
                "allows only update_progress / "
                "end_session."
            )
        if not is_default and self.turns_since_update >= STALE_TICK_AFTER:
            return (
                f"⚠ {self.turns_since_update} turns since last "
                "update_progress. If the current step's intent is "
                "achieved, flip its status now; if you're stuck, re-plan."
            )
        return None


def inject_tail(messages: list[Message], plan: Plan) -> list[Message]:
    """Return `messages + [plan-tail UserMessage]`. Original list untouched."""
    return messages + [UserMessage(content=plan.render())]
