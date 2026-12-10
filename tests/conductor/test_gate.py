"""Tests for `physiclaw.conductor.walk.gate` — the consent transitions
(quote, hold, consent, spend) and the suspension projection that
carries them across wakes."""

from __future__ import annotations

import pytest

from physiclaw.conductor.walk.gate import Gate
from physiclaw.conductor.walk.money import Price


def test_gate_quote_records_the_total_and_its_labels() -> None:
    gate = Gate()

    gate.quote(45.0, ("合计", "实付"), currency="¥")

    assert (gate.quoted, gate.total_label, gate.consented) == (
        45.0,
        ("合计", "实付"),
        None,
    )


def test_gate_hold_awaits_from_zero_silence() -> None:
    gate = Gate(silence=3)

    gate.hold()

    assert (gate.awaiting, gate.silence) == (True, 0)


def test_gate_consent_binds_the_quote_and_ends_the_hold() -> None:
    gate = Gate(awaiting=True)
    gate.quote(45.0, ("合计",), currency="¥")

    gate.consent()

    assert (gate.consented, gate.awaiting) == (45.0, False)


def test_gate_consent_without_a_quote_binds_nothing() -> None:
    gate = Gate(awaiting=True)

    gate.consent()

    assert (gate.consented, gate.awaiting) == (None, False)


def test_gate_spend_returns_the_price_once_and_clears_the_money() -> None:
    gate = Gate()
    gate.quote(45.0, ("合计",), currency="¥")
    gate.consent()

    assert gate.spend() == Price("¥", 45.0)
    assert gate.spend() is None
    assert gate.consented is None and gate.quoted is None and gate.currency is None
    assert gate.total_label == ()


def test_gate_total_label_survives_the_suspension() -> None:
    gate = Gate(quoted=45.0, consented=45.0, currency="¥", total_label=("合计", "实付"))

    restored = Gate.from_suspended(gate.to_suspended())

    assert restored.total_label == ("合计", "实付") and restored.consented == 45.0


def test_revisions_stay_with_the_run_across_suspension() -> None:
    gate = Gate()
    assert gate.take_revision("first", 1) == 1
    restored = Gate.from_suspended(gate.to_suspended())
    assert restored.take_revision("first", 1) is None
    assert restored.take_revision("second", 1) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"quoted": None},
        {"quoted": 44.0},
        {"consented": True},
        {"quoted": 1.005, "consented": 1.005},
        {"quoted": float("inf"), "consented": float("inf")},
        {"currency": None},
    ],
)
def test_invalid_saved_consent_is_rejected(changes):
    gate = Gate()
    gate.quote(45.0, ("合计",), currency="¥")
    gate.consent()
    with pytest.raises(ValueError, match="saved"):
        Gate.from_suspended({**gate.to_suspended(), **changes})


def test_invalid_revision_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="revision counts"):
        Gate.from_suspended({"revisions_by_run": {"leg": -1}})
