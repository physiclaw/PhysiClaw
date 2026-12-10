"""Track a running playbook's inputs, step outputs, messages, and recorded payments.

Checkpoints and summaries use this record to retain work already done, including
results from earlier rounds.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from physiclaw.common.text import clip
from physiclaw.conductor.spec.conventions import ROUND_DONE, ROUND_MISS
from physiclaw.conductor.walk.money import plain, valid_amount
from physiclaw.conductor.walk.suspension import (
    LedgerState,
    saved_mapping,
    saved_record,
    saved_strings,
)


def round_prefix(run_id: str, key: str) -> str:
    """The name a run's round keeps its record under: `<run>[<key>]`,
    the key being the item (empty for a plain run). An identity, not
    prose: it is looked up by, so it is the line verbatim."""
    return f"{run_id}[{key}]"


@dataclass
class Ledger:
    ref: str  # the playbook ref, as every line names it
    task: dict[str, str]  # the playbook's inputs — what was asked
    decided: dict[str, str] = field(default_factory=dict)  # node.field → value
    # A revised step's last answer (`unsettle`): no longer a decision
    # the walk stands on, still what that step's own prompt re-reads.
    previous: dict[str, str] = field(default_factory=dict)
    # A run's rounds, each its own small record under `round_prefix`:
    # the round's agents' outputs (`node.field`), its returns (`field`),
    # and `done` ("done" / "missed", with `miss` the reason). Kept
    # apart from `decided`, which is the route's own and what recaps
    # and the stepping position print.
    rounds: dict[str, dict[str, str]] = field(default_factory=dict)
    said: list[str] = field(default_factory=list)  # messages sent to the user
    answers: dict[str, str] = field(default_factory=dict)  # ask id → yes/no
    refused: dict[str, int] = field(default_factory=dict)  # never_tap target → tries
    paid_by_currency: dict[str, float] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)  # every fact, one clause, in order
    reported: int = 0  # how many events the thread has carried to the model
    _offered: int = 0  # how many the call in flight carried

    def __post_init__(self) -> None:
        if self.task and not self.events:
            self._seed()

    def _seed(self) -> None:
        """The account always opens with what was asked — the one place
        that clause is spelled."""
        self.events.append(_asked(self.task))

    # ---- the writers: one fact, both views ----

    def decide(self, key: str, value: str) -> None:
        self.decided[key] = value
        self.previous.pop(key, None)
        self.events.append(f"decided {key}={clip(value, 120)!r}")

    def unsettle(self, node_id: str) -> None:
        """A revision re-runs `node_id`: its outputs leave `decided` (an
        opening walks past a pure-text agent whose outputs are on
        record) and become its `previous` answer until it answers again.
        The events already say why."""
        for key in [k for k in self.decided if k.split(".", 1)[0] == node_id]:
            self.previous[key] = self.decided.pop(key)

    def say(self, text: str) -> None:
        self.said.append(text)
        self.events.append(f"sent to the user: {clip(text, 160)!r}")

    # ---- a run's rounds: one record per round, under its prefix ----

    def decide_in_round(self, prefix: str, key: str, value: str) -> None:
        """An agent's return field inside a round — the round's record,
        and the same clause `decide` writes, named by the round."""
        self.rounds.setdefault(prefix, {})[key] = value
        self.events.append(f"decided {prefix}.{key}={clip(value, 120)!r}")

    def round_done(self, prefix: str, returns: dict[str, str]) -> None:
        """A round of a `run` ended: its returns and the done mark, one
        clause for the account."""
        record = self.rounds.setdefault(prefix, {})
        record.update(returns)
        record[ROUND_DONE] = "done"
        self.events.append(
            f"round {prefix} done" + (": " + _pairs(returns, 80) if returns else "")
        )

    def round_missed(self, prefix: str, reason: str) -> None:
        """A round the run declared skippable handed over: recorded as
        missed, with the reason its returns will carry."""
        record = self.rounds.setdefault(prefix, {})
        record[ROUND_DONE] = "missed"
        record[ROUND_MISS] = reason
        self.events.append(f"round {prefix} missed: {clip(reason, 120)}")

    def round_finished(self, prefix: str) -> bool:
        return ROUND_DONE in self.rounds.get(prefix, {})

    def round_count(self, run_id: str) -> int:
        """How many rounds this run has a record for — what it has already
        WALKED, which is what a `rounds:` budget bounds."""
        head = round_prefix(run_id, "")[:-1]  # `<run>[`
        return sum(p.startswith(head) for p in self.rounds)

    def round_values(self, prefix: str) -> dict[str, str]:
        """A round's own record, keys as the round's refs spell them
        (`node.field`, `field` for its returns)."""
        return dict(self.rounds.get(prefix, {}))

    def round_return(self, prefix: str, field: str) -> str | None:
        """A done round's return; None for a round still to do or one
        that missed (its `miss` reason stays in the record)."""
        record = self.rounds.get(prefix, {})
        return record.get(field) if record.get(ROUND_DONE) == "done" else None

    def note(self, text: str) -> None:
        """What a step reported, in its own words — an event only: no
        exit renders notes as a field, the thread reads them in order
        with everything else. Capped like `say`: most of these are
        model-written prose, and they ride the next call's block."""
        self.events.append(clip(text, 160))

    def answered(self, ask: str, verdict: str) -> None:
        """How the user answered an ask. No event of its own: the
        journal line written beside it already says it in words, with
        the reply verbatim and who read it. The field is what an exit
        renders — a payment ask left a consent amount, but any other
        ask left nothing an exit could see."""
        self.answers[ask] = verdict

    def refuse(self, target: str) -> None:
        """A guard rail turned a move away (`never_tap`). Counted rather
        than noted, because a stop's day line would otherwise read like
        any other failed step — and a walk where this fires is a prompt
        or a route to fix, told to the reader who would fix it."""
        self.refused[target] = self.refused.get(target, 0) + 1

    @property
    def paid_text(self) -> str:
        return ", ".join(
            plain(value, sign) for sign, value in self.paid_by_currency.items()
        )

    def pay(self, amount: float, currency: str) -> None:
        total = self.paid_by_currency.get(currency, 0.0) + amount
        self.paid_by_currency[currency] = round(total, 2)
        self.events.append(f"paid {plain(amount, currency)}")

    # ---- the thread's position ----

    def offer(self) -> list[str]:
        """The clauses no model call has carried yet, and a note of how
        far this one reaches. A fact landing while the model answers is
        left for the next call rather than lost."""
        self._offered = len(self.events)
        return self.events[self.reported :]

    def commit(self) -> None:
        """The offered call came back: everything it carried is
        reported."""
        self.reported = self._offered

    # ---- the readers ----

    def account(self) -> list[str]:
        """The walk's doings as clauses, one per fact that exists: what
        was asked, decided, said. Money is deliberately absent — each
        exit warns about it in its own voice (`recap` for the plain
        ones, the brief and a stop for the loud ones)."""
        parts: list[str] = []
        if self.task:
            parts.append(_asked(self.task))
        if self.decided:
            parts.append("decided " + _pairs(self.decided, 120))
        if self.rounds:
            parts.append(
                "rounds "
                + _pairs(
                    {p: r.get(ROUND_DONE, "open") for p, r in self.rounds.items()}, 40
                )
            )
        if self.answers:
            parts.append("answered " + _pairs(self.answers, 40))
        if self.refused:
            parts.append(
                "refused "
                + ", ".join(f"{n}× a tap on {t}" for t, n in self.refused.items())
            )
        if self.said:
            n = len(self.said)
            parts.append(
                f"said {n} message{'s' if n != 1 else ''}, last {clip(self.said[-1], 120)!r}"
            )
        return parts

    def recap(
        self, lead: str, *, consented: float | None = None, currency: str | None = None
    ) -> str:
        """One line: how the walk ended, its account, then the money —
        the plain rendering, for an exit that is not a warning."""
        parts = [lead, *self.account()]
        if consented is not None:
            parts.append(f"user consented to {plain(consented, currency)}, not paid")
        if self.paid_by_currency:
            parts.append(f"paid {self.paid_text}")
        return "; ".join(parts)

    def to_suspended(self) -> LedgerState:
        """The parts a suspension carries to the next wake (the task
        rides as the walk's own `values`)."""
        return {
            "outputs": dict(self.decided),
            "previous": dict(self.previous),
            "rounds": {p: dict(r) for p, r in self.rounds.items()},
            "said": list(self.said),
            "answers": dict(self.answers),
            "refused": dict(self.refused),
            "paid_by_currency": dict(self.paid_by_currency),
            "events": list(self.events),
        }

    def restore(self, data: Mapping[str, object]) -> None:
        """Restore the saved account and offer its full history to the new thread."""
        self.decided = saved_record(data["outputs"])
        self.previous = saved_record(data["previous"])
        rounds = data["rounds"]
        if not isinstance(rounds, dict):
            raise ValueError("invalid saved rounds")
        self.rounds = {key: saved_record(record) for key, record in rounds.items()}
        self.answers = saved_record(data["answers"])
        refused: dict[str, int] = {}
        for key, count in saved_mapping(data["refused"]).items():
            if not isinstance(key, str) or type(count) is not int or count < 0:
                raise ValueError("invalid saved refusal counts")
            refused[key] = count
        self.refused = refused
        self.said = saved_strings(data["said"])
        totals = data["paid_by_currency"]
        if not isinstance(totals, dict) or any(
            not sign or not valid_amount(value) for sign, value in totals.items()
        ):
            raise ValueError("invalid saved payment totals")
        self.paid_by_currency = totals.copy()
        self.events = saved_strings(data["events"])
        self.reported = self._offered = 0


def _asked(task: dict[str, str]) -> str:
    return "asked " + _pairs(task, 80)


def _pairs(mapping: dict[str, str], width: int) -> str:
    return ", ".join(f"{k}={clip(v, width)!r}" for k, v in mapping.items())
