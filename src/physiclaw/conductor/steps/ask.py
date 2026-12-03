"""The `ask` step — message the user and HOLD for approval.

The playbook's `message:` goes verbatim over the channel (`speak.py`
is the shared voice); the step polls the thread for a reply (the ask's
own `wait:` cadence and silent rounds, then the session suspends for
the next wake), reads the reply against the words the ask itself
declares (`yes:` / `no:`, `reply.py`), and on consent binds the money
numbers the following payment move spends. A deny is answered with the
ask's own `denied:` line when it declares one, then the entry's
`on_fail` word ends the walk (a stop, or the model's brief); a reply
the declared words do not cover hands over — the model reads the
thread, the conductor never guesses. A payment ask reads the sheet
total off the waypoint before it, once that page reads — the amount
beside the label its `total_label:` names — and quotes it in the message:
the ask IS the consent record, and the label it read by is what the
pay move reads the total by again before it fires.
"""

import logging
import unicodedata

from physiclaw.common import gesture_vocab
from physiclaw.common.text import clip
from physiclaw.conductor.micro.decision import (
    ASK,
    READ_REPLY,
    REPLY_CONFIRM,
    REPLY_DENY,
    MicroOutcome,
    MicroRequest,
)
from physiclaw.conductor.spec import reply
from physiclaw.conductor.spec.conventions import page_id
from physiclaw.conductor.spec.model import AskNode
from physiclaw.conductor.spec.pack import qualified_macro
from physiclaw.conductor.spec.refs import REF, TOKEN_RE, fill_refs
from physiclaw.conductor.walk import money, speak
from physiclaw.conductor.walk.surface import Step, Turn, Walk
from physiclaw.contract.dto import AssistantMessage

KIND_ASK_SENT = "ask-sent"
KIND_ASK_WAIT = "ask-wait"
KIND_ASK_PEEK = "ask-peek"
KIND_ASK_OPEN = "ask-open"
KIND_ASK_RESUME = "ask-resume"
KIND_ASK_DENIED = "ask-denied"
log = logging.getLogger(__name__)


class AskStep(Step[AskNode]):
    kinds = frozenset(
        {
            KIND_ASK_SENT,
            KIND_ASK_WAIT,
            KIND_ASK_PEEK,
            KIND_ASK_OPEN,
            KIND_ASK_RESUME,
            KIND_ASK_DENIED,
        }
    )

    def __init__(self, walk: Walk, node: AskNode) -> None:
        super().__init__(walk, node)
        # A vague reply's reading in flight, and the replies it read.
        self.sent: MicroRequest | None = None
        self.new: list[str] = []
        # Approval needs the current ask's position, including when the
        # model interprets the reply on the next resolve() call.
        self.ask_placed = False

    def open(self) -> Turn:
        if self.walk.gate.awaiting:
            # Suspended-at-gate resume: the ask was sent before the
            # suspension — go straight to reading the thread.
            return self._peek()
        return self._start()

    def landed(self, kind: str) -> Turn:
        walk = self.walk
        if kind == KIND_ASK_SENT:
            stop = speak.sent_landed(walk, on_deny=self._denied, on_other=walk.revise)
            if stop is not None:
                return stop
            walk.gate.hold()
            log.info(
                "Waiting for user reply: %s",
                walk.gate.ask or self.node.message,
                extra={
                    "event": "task.waiting_for_user",
                    "console": True,
                    "console_message": "Waiting for your reply: "
                    + clip(" ".join((walk.gate.ask or self.node.message).split()), 200),
                },
            )
            return self._wait()
        if kind == KIND_ASK_WAIT:
            return self._peek()
        if kind == KIND_ASK_RESUME:
            # The resume macro landed; the next node's own checks judge
            # the landing.
            return walk.advance_cursor()
        if kind == KIND_ASK_DENIED:
            # The user is answered; now the entry's word — nothing else
            # of this ask remains to run.
            return speak.deny(walk, answered=True)
        return self._check()  # KIND_ASK_PEEK / KIND_ASK_OPEN

    def _start(self) -> Turn:
        """Send the ask. A payment ask reads the sheet total off the
        waypoint before it, once that page reads — never whatever screen
        happened to come last — the amount beside the label its `total_label:`
        declares — and quotes it: the message IS the consent record."""
        node, walk = self.node, self.walk
        message = node.message
        if node.pays:
            # The sheet is the waypoint before the ask — that page, not
            # any own-pack page the phone happens to show.
            assert walk.verdict is not None
            wrong = walk.verdict.mismatch(page_id(walk.app, node.enter))
            if wrong is not None:
                return walk.handover(
                    f"ask {node.id!r} reads its total off {node.enter!r} "
                    f"({wrong}) — refusing to ask blind"
                )
            assert walk.screen is not None  # a verified verdict was read off it
            total = money.declared_price(walk.screen, node.total_label)
            if total is None:
                return walk.handover(
                    f"ask {node.id!r}: no amount readable beside "
                    f"{' / '.join(node.total_label)} on the sheet"
                )
            # The number the user will see is the number they consent
            # to — and, at fire time, the bound.
            payment_message = _payment_message(message, total.currency)
            if payment_message is None:
                return walk.handover(
                    f"ask {node.id!r}: message currency differs from the sheet"
                )
            message = payment_message
            walk.gate.quote(
                total.amount, tuple(node.total_label), currency=total.currency
            )
        text = str(
            fill_refs(message, self._values(), where=f"ask {node.id!r} `message`")
        )
        return speak.send(walk, KIND_ASK_SENT, text, node.yes, node.no)

    def _values(self) -> dict[str, str]:
        """The slots an ask's texts may quote — the walk's refs, bounded
        for a message a person reads (`speak.for_message`), plus
        `{ask.total}` once a payment ask has read its sheet. The total is
        added AFTER the bound: it is a number this step read off a
        verified page, not something a screen wrote."""
        walk = self.walk
        values = speak.for_message(walk.ref_values())
        if walk.gate.quoted is not None:
            values = {**values, "ask.total": money.plain(walk.gate.quoted)}
        return values

    def _check(self) -> Turn:
        """One reply-evaluation round over the freshly peeked thread:
        new-message precondition, then the ask's own words."""
        node, walk = self.node, self.walk
        gate = walk.gate
        wrong = speak.thread_mismatch(walk)
        if wrong is not None:
            reopen = self._reopen()
            if reopen is not None:
                return reopen
            return walk.handover(f"cannot reach the user thread ({wrong})")
        new, self.ask_placed = speak.read_replies(walk)
        if not new:
            gate.silence += 1
            if gate.silence >= node.silence_rounds:
                return walk.suspend()
            return self._wait()
        verdict = speak.verdict(walk, new)
        if verdict is reply.Answer.DENY:
            return self._settled(False, new[-1])
        if verdict is reply.Answer.CONFIRM:
            return self._settled(True, new[-1])
        # The declared words do not cover it ("ok, but make it two
        # boxes", a question, a hold): the model that read the request
        # reads the reply, in the session's thread; "other" still hands
        # over — the conductor never guesses about money.
        self.new = new
        self.sent = walk.thread.request(
            READ_REPLY,
            node.id,
            (),
            {ASK: gate.ask or node.message},
            ledger=walk.ledger,
            listing="\n".join(new),
            frame=walk.frame,
            thinking=node.think,
        )
        return self.sent

    def resolve(self, outcome: MicroOutcome | None) -> Turn:
        node, walk = self.node, self.walk
        replies = " / ".join(self.new)
        if outcome is not None:
            assert self.sent is not None
            walk.thread.settle(self.sent, outcome, walk.ledger)
            if outcome.out == REPLY_CONFIRM:
                return self._settled(True, replies, by_model=True)
            if outcome.out == REPLY_DENY:
                return self._settled(False, replies, by_model=True)
        # No outcome and "other" mean the same thing to the gate: the
        # words could not decide and neither could the model — a
        # revision, when the run around this ask declared one; else the
        # conductor never guesses about money.
        return walk.revise(replies) or walk.handover(
            f"ask {node.id!r}: reply {replies!r} matches none of its yes/no words "
            "and could not be read as one — read the thread and decide before "
            "any irreversible move"
        )

    def _settled(self, ok: bool, replies: str, *, by_model: bool = False) -> Turn:
        """Record the verdict and take the branch it implies — one word
        for one boolean, whether the declared yes/no words read the
        reply or the model did.

        The ledger keeps it as an ANSWER, in the ask's own `yes:`/`no:`
        vocabulary: a payment ask leaves a consent amount an exit can
        warn about, but any other ask left only a journal line, and
        those reach no reader outside the session thread — so a walk
        that got a yes and handed over later never told the model the
        user had already agreed. The journal line beside it keeps the
        reply verbatim and says who read it."""
        walk, node = self.walk, self.node
        if ok and not self.ask_placed:
            # Dismissing the keyboard can expose old messages absent
            # from the baseline. Neither literal nor model-read assent
            # is consent without the current ask above it. A denial
            # still stops the walk even when its ask is offscreen.
            return walk.handover(
                f"ask {node.id!r}: read a yes, but the ask itself is not on the "
                "thread — read it yourself before any irreversible move"
            )
        how = ", read by the model" if by_model else ""
        verb = "confirmed" if ok else "declined"
        walk.gate.replies.append(replies)
        walk.ledger.answered(node.id, "yes" if ok else "no")
        walk.journal(f"user {verb} {node.approve} ({replies!r}{how})")
        return self._confirmed() if ok else self._denied()

    def _denied(self) -> Turn:
        """A no: the walk answers it itself when the ask declared a
        `denied:` line — from the thread it is reading, the same slots
        the ask could quote — and the entry's word follows its landing;
        without one, the word at once."""
        node, walk = self.node, self.walk
        if node.denied is None:
            return speak.deny(walk)
        text = str(
            fill_refs(node.denied, self._values(), where=f"ask {node.id!r} `denied`")
        )
        return speak.send(walk, KIND_ASK_DENIED, text)

    def _confirmed(self) -> Turn:
        node, walk = self.node, self.walk
        # Informed consent binds the money predicates: the quoted total
        # becomes the consented one.
        walk.gate.consent()
        if node.resume is not None:
            return walk.synth(
                KIND_ASK_RESUME,
                f"conductor: back to the app via {node.resume}",
                gesture_vocab.RUN_MACRO,
                {"name": qualified_macro(walk.app, node.resume)},
            )
        return walk.advance_cursor()

    def _reopen(self) -> AssistantMessage | None:
        """The thread is not on screen: reopen it ONCE per ask via the
        channel's open macro — None when there is none, or it already
        ran."""
        walk = self.walk
        if not (walk.channel and walk.channel.open) or walk.gate.tried_open:
            return None
        walk.gate.tried_open = True
        return walk.synth(
            KIND_ASK_OPEN,
            "conductor: reopening the user thread",
            gesture_vocab.RUN_MACRO,
            {"name": walk.channel.open},
            channel=True,
        )

    def _wait(self) -> AssistantMessage:
        return self.walk.synth(
            KIND_ASK_WAIT,
            "conductor: waiting for the user's reply",
            "wait",
            {"seconds": self.node.wait_seconds},
        )

    def _peek(self) -> AssistantMessage:
        return self.walk.synth(
            KIND_ASK_PEEK,
            "conductor: checking for a reply",
            gesture_vocab.PEEK,
            {},
            channel=True,
        )


def _payment_message(template: str, currency: str) -> str | None:
    """Show the sheet's currency at each total, respecting authored signs."""
    for token in reversed(list(TOKEN_RE.finditer(template))):
        if token[REF] != "ask.total":
            continue
        before = template[: token.start()].rstrip()[-1:]
        after = template[token.end() :].lstrip()[:1]
        signs = [c for c in (before, after) if c and unicodedata.category(c) == "Sc"]
        if any(unicodedata.normalize("NFKC", c) != currency for c in signs):
            return None
        if not signs:
            template = template[: token.start()] + currency + template[token.start() :]
    return template
