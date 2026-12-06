"""Session — ephemeral per-session state shared by the engine and local tools.

One `Session` lives exactly as long as one engine session attempt
(`engine._run_session`). Local tool handlers (`builtin_tool`) mutate it —
`end_session` sets the sentinel, `add_pitfall` / `save_memory` flip the
close-gate inputs — and the engine reads it between turns.

Only genuinely *shared* state belongs here. State scoped to a single
behavioral policy (e.g. a gate's one-shot corrective flag) lives on the
policy object instead (`policy.py`), where fresh-per-session construction
makes the one-shot semantics structural.
"""

from dataclasses import dataclass, field
from uuid import uuid4

from physiclaw.agent import layout
from physiclaw.agent.engine.facts import FactualState
from physiclaw.agent.engine.plan import Plan
from physiclaw.agent.engine.provenance import PluginBinding
from physiclaw.agent.engine.stuck import StuckGuard
from physiclaw.contract.dto import ToolResultMessage


@dataclass
class Session:
    """Ephemeral state the engine and local tools share for one session."""

    session_id: str = field(default_factory=lambda: uuid4().hex)
    sentinel_status: str | None = None
    sentinel_recap: str = ""
    created_job_ids: set[str] = field(default_factory=set)
    # Restart with the original triggers so the system prompt includes
    # the newly learned layout.
    restart_for_setup: bool = False
    # A session that exhausted its wall-clock budget cannot retry.
    budget_exhausted: bool = False
    # Empty summaries can leave the placeholder unchanged. Track the first
    # collapse explicitly to select the next threshold.
    collapsed_once: bool = False
    # Only add_pitfall satisfies the checkpoint. The stuck count
    # helps tailor the prompt.
    added_pitfalls: bool = False
    stuck_events: int = 0
    # Record only macros that aborted after attempting a gesture.
    failed_macros: set[str] = field(default_factory=set)
    # At close, prompt once if memory cues accumulated without a save.
    memory_cues: list[str] = field(default_factory=list)
    saved_memory: bool = False
    plan: Plan = field(default_factory=Plan)
    scratchpad: str = ""
    # At forced close, reflection needs the entire plan and scratchpad history.
    plan_log: list[tuple[int, str]] = field(default_factory=list)
    scratchpad_log: list[tuple[int, str]] = field(default_factory=list)
    guard: StuckGuard = field(default_factory=StuckGuard)
    # Cross-call keyboard belief for the layout lint (see KeyboardTracker).
    kb: layout.KeyboardTracker = field(default_factory=layout.KeyboardTracker)
    # Host-selected binding while dispatch runs; no message can supply it.
    active_plugin: PluginBinding | None = None
    facts: FactualState = field(default_factory=FactualState)
    # Latest private context-write receipts per producer. Shared facts redact
    # notes and interpretation; their author still needs its validation errors.
    # The LLM consumes its own entry. These never enter a TurnInput snapshot.
    context_receipts: dict[str, dict[str, ToolResultMessage]] = field(
        default_factory=dict
    )
    # Exclude plugin turns so a long playbook cannot trigger a
    # premature plan check.
    model_turns: int = 0
