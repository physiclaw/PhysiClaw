"""Track an outstanding request for approval, its reply baseline, and any quoted or
approved total.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from physiclaw.conductor.walk.money import Price, valid_amount
from physiclaw.conductor.walk.suspension import GateState, saved_strings


def _saved_words(value: object) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(word, (str, int, float)) for word in value
    ):
        raise ValueError("invalid saved gate text")
    return [str(word) for word in value]


@dataclass
class Gate:
    ask: str = ""
    baseline: set[str] = field(default_factory=set)
    quoted: float | None = None
    consented: float | None = None
    currency: str | None = None
    # The ask's `total_label:` readings — the fire-time check reads the
    # total by them, exactly as the ask quoted it.
    total_label: tuple[str, ...] = ()
    silence: int = 0
    awaiting: bool = False  # ask sent, polling for the reply
    # The reply words the last LANDED send declared (already in
    # `reply.normalize` space) — what every read of the thread after it
    # matches: this ask's check, a later send's landing. `next_words`
    # holds the words of a send still in flight.
    yes: tuple[str, ...] = ()
    no: tuple[str, ...] = ()
    next_words: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    tried_open: bool = False
    # Every reply an ask of this walk read, verbatim, in order — the
    # `{ask.replies}` slot a prompt may quote (a revision re-reads the
    # request with them) — and how many revisions the walk has taken.
    replies: list[str] = field(default_factory=list)
    revisions_by_run: dict[str, int] = field(default_factory=dict)

    def take_revision(self, run_id: str, limit: int) -> int | None:
        """Spend one revision of this run and return its new count."""
        count = self.revisions_by_run.get(run_id, 0) + 1
        if count > limit:
            return None
        self.revisions_by_run[run_id] = count
        return count

    def opened(self, text: str, yes: tuple[str, ...], no: tuple[str, ...]) -> None:
        """An ask goes out: the question, and the words its reply will
        be judged by once it lands."""
        self.ask = text
        self.next_words = (yes, no)
        self.tried_open = False

    def abandon_ask(self) -> "Gate":
        """Leave the ask the cursor was holding (a stepping JUMP): the
        ask text, its reply words, the thread snapshot they were read
        against, and the hold — a later send's landing must not read a
        reply staged for THAT ask as its own. Consent is kept: a jump
        onto the payment move after a confirmed ask is how it is
        stepped. Returns self."""
        self.ask = ""
        self.baseline = set()
        self.awaiting = False
        self.yes = self.no = ()
        return self

    def rewind_ask(self, seen: set[str]) -> "Gate":
        """Leave the ask for a RE-PLAN (`revise`): the hold and the ask
        text go, the conversation does not. The thread snapshot becomes
        the screen just read (`seen`) and the declared words stay, so a
        `no:` typed while the walk is off re-planning is still new, and
        still a no, at the next send's landing — which after a re-plan
        is usually a `tell` with no words of its own. Emptying either,
        as a stepping jump does, would baseline that cancellation away
        unread: the one thing `speak.sent_landed` exists to prevent."""
        self.ask = ""
        self.awaiting = False
        self.baseline = seen
        return self

    # ---- consent: quote, hold, bind, spend — the gate's own moves ----

    def quote(self, total: float, labels: tuple[str, ...], *, currency: str) -> None:
        """A payment ask read its sheet: the amount the message quotes,
        and the label readings the fire-time check reads it by again."""
        self.quoted = total
        self.consented = None
        self.currency = currency
        self.total_label = labels

    def hold(self) -> None:
        """The ask landed on the thread: poll for the reply from zero."""
        self.awaiting = True
        self.silence = 0

    def consent(self) -> None:
        """A yes ends the hold and binds the quoted total as the
        consented one — None for an ask that quoted nothing."""
        self.consented = self.quoted
        self.awaiting = False

    def spend(self) -> Price | None:
        """Consent is CONSUMED by firing: a later payment needs its own
        gate's fresh confirm, never this one's leftovers. Returns the
        price that fired, including the original currency."""
        if self.consented is None:
            return None
        if not self.currency:
            raise ValueError("payment requires a currency")
        price = Price(self.currency, self.consented)
        self.consented = self.quoted = None
        self.total_label = ()
        self.currency = None
        return price

    def to_suspended(self) -> GateState:
        """The persisted projection — the one field list, beside the
        fields. Counters and the in-flight handshake deliberately reset
        on resume; `consented` persists so a post-consent suspension can
        never resume into a refused payment."""
        return {
            "ask_text": self.ask,
            "baseline": sorted(self.baseline),
            "quoted": self.quoted,
            "consented": self.consented,
            "currency": self.currency,
            "total_label": list(self.total_label),
            "awaiting": self.awaiting,
            "yes": list(self.yes),
            "no": list(self.no),
            "replies": list(self.replies),
            "revisions_by_run": self.revisions_by_run.copy(),
        }

    @classmethod
    def from_suspended(cls, data: Mapping[str, object]) -> "Gate":
        quoted, consented = data.get("quoted"), data.get("consented")
        currency = data.get("currency")
        if quoted is not None and (
            not valid_amount(quoted) or not isinstance(currency, str) or not currency
        ):
            raise ValueError("invalid saved payment quote")
        if consented is not None and (
            not valid_amount(consented) or consented != quoted
        ):
            raise ValueError("saved consent does not match the quote")
        if currency is not None and not isinstance(currency, str):
            raise ValueError("invalid saved payment currency")
        counts = data.get("revisions_by_run")
        if not isinstance(counts, dict) or any(
            type(count) is not int or count < 0 for count in counts.values()
        ):
            raise ValueError("invalid suspended revision counts")
        ask = data.get("ask_text", "")
        awaiting = data.get("awaiting", False)
        if not isinstance(ask, str) or not isinstance(awaiting, bool):
            raise ValueError("invalid saved gate state")
        return cls(
            ask=ask,
            baseline=set(saved_strings(data.get("baseline", []))),
            quoted=quoted,
            consented=consented,
            currency=currency,
            total_label=tuple(_saved_words(data.get("total_label", []))),
            awaiting=awaiting,
            yes=tuple(_saved_words(data.get("yes", []))),
            no=tuple(_saved_words(data.get("no", []))),
            replies=_saved_words(data.get("replies", [])),
            revisions_by_run=counts.copy(),
        )
