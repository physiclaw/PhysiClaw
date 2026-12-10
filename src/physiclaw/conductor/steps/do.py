"""Run a playbook macro between its declared entry and landing page checks.

An opening macro can start on any screen. A payment step also checks its approved
total before requesting the action.
"""

from physiclaw.common import gesture_vocab
from physiclaw.conductor.spec.conventions import page_id
from physiclaw.conductor.spec.model import DoNode
from physiclaw.conductor.spec.pack import qualified_macro
from physiclaw.conductor.spec.refs import fill_args
from physiclaw.conductor.walk import money, recover
from physiclaw.conductor.walk.surface import Step, Turn

KIND_RUN = "do"


class DoStep(Step[DoNode]):
    kinds = frozenset({KIND_RUN})

    def open(self) -> Turn:
        walk, node = self.walk, self.node
        gate = walk.enter_gate(node)
        if gate is not None:
            return gate
        if node.pays:
            blocked = money.payment_block(
                walk.verdict,
                walk.screen,
                walk.app,
                f"payment move {node.id!r}",
                consented=walk.gate.consented,
                currency=walk.gate.currency,
                total_label=walk.gate.total_label,
            )
            if blocked is not None:
                return walk.handover(blocked)
        inputs = fill_args(node.args, walk.ref_values(), f"move {node.id!r}")
        args: dict[str, object] = {"name": qualified_macro(walk.app, node.macro)}
        if inputs:
            args["inputs"] = inputs
        if node.pays:
            walk.spend_consent()
        return walk.synth(
            KIND_RUN,
            f"conductor: move {walk.course.label()} — "
            f"macro {node.macro}, verify {node.verify}",
            gesture_vocab.RUN_MACRO,
            args,
        )

    def landed(self, kind: str) -> Turn:
        walk, node = self.walk, self.node
        # Whatever the verify check says next, money may have moved:
        # the purchase line lands the moment the result does.
        walk.log_purchase()
        assert walk.verdict is not None
        expected = page_id(walk.app, node.verify)
        wrong = walk.verdict.mismatch(expected)
        if wrong is not None:
            return walk.recover_or_handover(
                node,
                expected,
                recover.Mode.VERIFY,
                f"move {node.id!r} did not land on {node.verify!r} ({wrong})",
            )
        # Record successful moves and their verified pages in the session thread
        # so the summary can describe routes with few return fields. The
        # handover brief uses only typed ledger fields.
        walk.ledger.note(f"ran {node.macro}, now on {node.verify}")
        return walk.advance_cursor()
