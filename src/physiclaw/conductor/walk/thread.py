"""Maintain the model conversation shared by task selection, reply interpretation, and
the final playbook summary.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from physiclaw.conductor.micro.compose import settled
from physiclaw.conductor.micro.decision import (
    SINCE,
    Content,
    MicroOutcome,
    MicroRequest,
)
from physiclaw.conductor.walk.ledger import Ledger
from physiclaw.conductor.walk.suspension import ThreadState
from physiclaw.contract.dto import THINKING_LEVELS, ImageBlock, Thinking


@dataclass
class Thread:
    turns: list[tuple[str, Content]] = field(default_factory=list)
    # The think level the thread's first call was asked with (the boot's
    # `select` step declares it); later calls that name none inherit
    # it, so one conversation thinks at one depth — a call left at the
    # vendor's default on a thinking model would ruminate for minutes
    # over a record that needs none.
    thinking: Thinking | None = None

    def request(
        self,
        call: str,
        node_id: str,
        outcomes: tuple[str, ...],
        material: dict[str, str],
        *,
        ledger: Ledger,
        listing: str = "",
        frame: ImageBlock | None = None,
        context: str = "",
        thinking: Thinking | None = None,
    ) -> MicroRequest:
        """One call in the thread: the row's material, the ledger's
        delta since the last call, and every settled turn as history."""
        since = ledger.offer()
        # A step that names its own level wins for its own call; only
        # the FIRST level is remembered as the thread's. That honours
        # what the playbook wrote, at a price worth knowing: some
        # vendors invalidate the message-block cache when the thinking
        # parameter changes, so a thread whose calls disagree replays at
        # full price. Every shipped playbook says `off` throughout.
        if thinking is None:
            thinking = self.thinking
        elif self.thinking is None:
            self.thinking = thinking
        return MicroRequest(
            call=call,
            node_id=node_id,
            outcomes=outcomes,
            material={**material, SINCE: "\n".join(f"- {c}" for c in since)},
            listing=listing,
            context=context,
            frame=frame,
            history=tuple(self.turns),
            thinking=thinking,
        )

    def settle(self, req: MicroRequest, outcome: MicroOutcome, ledger: Ledger) -> None:
        """Append the exchange verbatim — the block exactly as sent, the
        reply in the contract's canonical spelling — and mark the ledger
        reported up to here, so the next call carries only what came
        after."""
        self.turns.extend(settled(req, outcome))
        ledger.commit()

    def to_suspended(self) -> ThreadState:
        """What survives a wake. The turns do NOT: a new wake is a new
        conversation. The think level does — it is a declaration, and
        without it a walk that resumes and finishes with no model call
        of its own would close at the vendor's default."""
        return {"think": self.thinking}

    def restore(self, data: Mapping[str, object]) -> None:
        """Restore the walk's declared thinking level."""
        think = data.get("think")
        self.thinking = think if think in THINKING_LEVELS else None
