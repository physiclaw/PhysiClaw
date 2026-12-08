"""Close a completed playbook and prepare its recap and optional memory entry.

When the summary call supplies no usable recap, the step uses the recorded playbook
outcomes and still requests a DONE close.
"""

from physiclaw.conductor.micro.decision import SUMMARIZE, MicroOutcome, MicroRequest
from physiclaw.conductor.walk.surface import Step, Turn, Walk


class CloseStep(Step[None]):
    def __init__(self, walk: Walk) -> None:
        super().__init__(walk, None)
        self.sent: MicroRequest | None = None
        n = len(walk.course)
        self.fallback = walk.ledger.recap(
            f"{walk.ledger.ref} completed ({n}/{n} nodes)"
        )

    def open(self) -> Turn:
        walk = self.walk
        self.sent = walk.thread.request(SUMMARIZE, "close", (), {}, ledger=walk.ledger)
        return self.sent

    def resolve(self, outcome: MicroOutcome | None) -> Turn:
        walk = self.walk
        if outcome is None:
            return walk.close_done(self.fallback, None)
        assert self.sent is not None
        walk.thread.settle(self.sent, outcome, walk.ledger)
        payload = outcome.payload or {}
        return walk.close_done(
            payload.get("recap") or self.fallback, payload.get("memory") or None
        )
