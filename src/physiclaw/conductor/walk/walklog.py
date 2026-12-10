"""Append playbook outcomes to runs.jsonl for offline run statistics."""

import json
import logging
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

from physiclaw.common import paths
from physiclaw.common.logger import iso_now
from physiclaw.common.text import append_text, clip
from physiclaw.conductor.spec.limits import REASON_CLIP

log = logging.getLogger(__name__)

RUNS_FILENAME = "runs.jsonl"


class Outcome(StrEnum):
    """Playbook walk outcomes shared by the run log, statistics, and replay."""

    COMPLETED = "completed"
    SUSPENDED = "suspended"
    HANDOVER = "handover"
    CRASHED = "crashed"
    # The session ended mid-walk. The next wake starts the route over.
    ABANDONED = "abandoned"


# The KPI's numerator, one home: suspensions are the walk working as
# designed and abandonments spent no model session — neither escalates.
ESCALATION_OUTCOMES = frozenset({Outcome.HANDOVER, Outcome.CRASHED})


def runs_file() -> Path:
    return paths.playbooks_dir() / RUNS_FILENAME


def record(
    *,
    app: str,
    playbook: str,
    outcome: Outcome,
    idx: int,
    nodes: int,
    node: str | None,
    reason: str = "",
    micros: int = 0,
    rescues: int = 0,
    values: Mapping[str, object] | None = None,
    paid_by_currency: dict[str, float] | None = None,
) -> None:
    """Append one walk's terminal line. Best-effort: a write failure logs
    and moves on — telemetry must never take down a session. `outcome`
    is coerced through `Outcome`, so a typo'd spelling at a call site
    raises rather than skewing the KPI."""
    try:
        outcome = Outcome(outcome)
    except ValueError:
        raise ValueError(f"unknown walk outcome {outcome!r}") from None
    line: dict[str, object] = {
        "ts": iso_now(),
        "session": paths.live_session_id(),
        "app": app,
        "playbook": playbook,
        "outcome": outcome,
        "node": node,
        "idx": idx,
        "nodes": nodes,
        "reason": _clip(reason),
        "micros": micros,
        "rescues": rescues,
        "values": {str(k): _clip(str(v)) for k, v in (values or {}).items()},
    }
    if paid_by_currency:
        line["paid_by_currency"] = paid_by_currency
    try:
        paths.playbooks_dir().mkdir(parents=True, exist_ok=True)
        append_text(runs_file(), json.dumps(line, ensure_ascii=False) + "\n")
    except Exception:
        log.warning("walk run log write failed", exc_info=True)


def _clip(text: str) -> str:
    return clip(text, REASON_CLIP)
