"""Prepare the handover summary that lets the general model continue a stopped playbook."""

from physiclaw.conductor.micro.prompts import DATA_STAMP
from physiclaw.conductor.walk import money
from physiclaw.conductor.walk.ledger import Ledger


def walk_brief(
    reason: str,
    *,
    ledger: Ledger,
    where: str,
    consented: float | None,
    currency: str | None = None,
    advice: str = "",
) -> str:
    """A handed-over walk's report: why, what the model taking over
    owes (`advice`, when the path left one), where (`Course.label`,
    the one prose reading of the cursor), and the walk's account
    (`Ledger.account` — the same facts every other exit reports) with
    the two money warnings that model must read."""
    parts = [f"conductor handing over: {reason}."]
    if advice:
        parts.append(f"{advice[0].upper()}{advice[1:]}.")
    parts.append(f"Walk {ledger.ref} stopped at {where}.")
    account = ledger.account()
    if account:
        parts.append(f"So far {DATA_STAMP}: " + "; ".join(account) + ".")
    if consented is not None:
        # Consent is CONSUMED by firing (program.py), so a consented
        # value surviving to the brief proves the payment did NOT fire.
        parts.append(
            f"The user consented to {money.plain(consented, currency)}; the payment has NOT been made."
        )
    if ledger.paid_by_currency:
        parts.append(
            f"A payment was FIRED before this stop (walk total {ledger.paid_text}) and its result "
            f"is unverified — {money.VERIFY_AFTER_PAY}."
        )
    parts.append(
        "The synthesized turns above are the walk so far; this turn's "
        "peek shows the current screen. Verify state before acting."
    )
    return " ".join(parts)


def stop_recap(reason: str, *, ref: str, where: str, ledger: Ledger) -> str:
    """A stop's last word: where the walk stood, the account, and whether
    money moved — after a fired payment a stop leaves what it paid for
    unverified. The money clause is a WARNING, not a tally, which is why
    it is worded here, not by `Ledger.recap`."""
    spent = (
        f"payment fired, unverified (walk total {ledger.paid_text})"
        if ledger.paid_by_currency
        else "nothing paid"
    )
    return "; ".join([f"{ref} stopped at {where} — {reason}", *ledger.account(), spent])
