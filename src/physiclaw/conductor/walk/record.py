"""Write playbook outcomes, session events, and activity log entries.

Only the first terminal outcome is recorded for a run. Dry programs omit the run
row and daily log entries but can still emit session events. Failed diagnostic
writes are logged.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, NotRequired, TypedDict

from physiclaw.common import daylog
from physiclaw.conductor.walk import money, walklog
from physiclaw.conductor.walk.walklog import Outcome
from physiclaw.contract.plugin import EventSink

if TYPE_CHECKING:
    from physiclaw.conductor.spec.match import Verdict

log = logging.getLogger(__name__)


class _RunFields(TypedDict):
    app: str
    playbook: str
    outcome: Outcome
    node: str | None
    idx: int
    nodes: int
    reason: str
    micros: int
    rescues: int
    paid_by_currency: NotRequired[dict[str, float]]


@dataclass
class Record:
    app: str
    playbook: str
    dry: bool
    # The session's event stream (`Trace.write`-shaped); None outside a
    # wake (a rehearsal, a replay, a stepping tool).
    events: EventSink | None = None
    # The walk's recorded outcome, None while it runs — set by the
    # first terminal moment and never again.
    outcome: Outcome | None = None
    # The running totals the purchase line will report, while
    # that daily-log line is not written yet. Never persisted: a
    # suspension logs before it writes (`Program.suspend`), so a
    # restored walk starts with nothing owed.
    purchase_owed: str | None = None

    def run(
        self,
        outcome: Outcome,
        *,
        idx: int,
        nodes: int,
        node: str | None,
        reason: str = "",
        micros: int = 0,
        rescues: int = 0,
        values: Mapping[str, object] | None = None,
        paid_by_currency: dict[str, float] | None = None,
    ) -> None:
        """The walk's one runs.jsonl line — first terminal moment wins.
        The keyword fields are the walk's position and counts
        (`walklog.record`'s own)."""
        if self.outcome is not None:
            return
        self.outcome = outcome
        # One set of fields, two readers: the session's event and the
        # runs row (which adds its stamp and the input values).
        fields: _RunFields = {
            "app": self.app,
            "playbook": self.playbook,
            "outcome": outcome,
            "node": node,
            "idx": idx,
            "nodes": nodes,
            "reason": reason,
            "micros": micros,
            "rescues": rescues,
        }
        if paid_by_currency:
            fields["paid_by_currency"] = dict(paid_by_currency)
        self._event("walk", fields)
        if not self.dry:
            walklog.record(**fields, values=values)

    def read(self, after: str, node: str | None, verdict: "Verdict") -> None:
        """Emit the page verdict for a screen reading, including its node and
        preceding action.
        """
        self._event(
            "walk_read",
            {
                "app": self.app,
                "playbook": self.playbook,
                "after": after,
                "node": node,
                "verdict": verdict.describe(),
                "kind": str(verdict.kind),
                "page": verdict.page_id,
            },
        )

    def _event(self, name: str, fields: Mapping[str, object]) -> None:
        """One event into the session's stream, when one is listening —
        fail-open."""
        if self.events is None:
            return
        try:
            self.events.write({"event": name, **fields})
        except Exception:
            log.warning("conductor %s event write failed", name, exc_info=True)

    def fired(self, paid: str) -> None:
        """A payment fired: its purchase line is owed, naming `paid`."""
        self.purchase_owed = paid

    def purchase(self, ref: str) -> None:
        """The doctrine's purchase line, written ONCE per fire as soon as
        its result lands, fails, or the session dies — whatever the next
        check says, money may have moved, and the daily log is the
        cross-wake record. Nothing owed is a no-op."""
        amount, self.purchase_owed = self.purchase_owed, None
        if amount is None:
            return
        self.day(
            f"conductor: {self.app}: payment fired, walk total {amount} "
            f"(playbook {ref}) — {money.VERIFY_AFTER_PAY}"
        )

    def day(self, entry: str) -> None:
        """One daily-log line in the agent's own convention, stamped —
        the walk's activity lands in the record the model reads at wake."""
        if self.dry:
            return
        try:
            daylog.append_log(daylog.stamped(entry))
        except Exception:
            log.warning("conductor daily-log write failed", exc_info=True)
