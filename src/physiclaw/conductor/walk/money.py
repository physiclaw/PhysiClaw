"""Money runs in code — the payment doctrine's predicates, one home.

Pure functions, deliberately free of walk state so the money
rules can be read (and audited) without the state machine around them.
The walk supplies the numbers and acts on the answers:

  - `declared_price` — the price beside the label the ask's `total_label:`
    names: the currency and amount the user consents to, read the
    same way again at fire time.
  - `fire_block` — the fire-time predicate, run against the CURRENT
    screen after the human's consent: the declared total must still
    match the consented currency and amount under the same label rule.
    Where the pack says the total is read is all the walk knows about
    money on the page; every other price on it (a promo card, an add-on
    carousel, a struck-through original) is not the order, and a page
    re-renders those between two frames. None = pay; else the bare
    reason.
  - `payment_block` — the one guard both payment steps call before
    they fire: `page_block`, then `fire_block`, the reason prefixed
    with the move it was guarding; the walk hands over on it.

Consent itself — quoting, binding, consuming — stays with the gate
(`gate.Gate`): consent is a conversation, these are arithmetic.
"""

import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal

from physiclaw.common.bbox import Bbox, center_of, same_line
from physiclaw.common.listing import Screen, label_hit
from physiclaw.conductor.spec.conventions import PRICE_RE, owned_by
from physiclaw.conductor.spec.match import Reading, Verdict

# The one sentence a fired-but-unverified payment leaves behind — the
# daily log and the handover brief say it alike.
VERIFY_AFTER_PAY = "verify what it paid for before paying again"

# A glyph alone cannot represent a qualified price such as US$45 or
# $45 CAD. Recognize code-shaped qualifiers without treating ordinary
# label text ("Total", "including tax", "优惠前") as price fragments.
_CURRENCY_PREFIX = re.compile(r"(?<![A-Za-z])[A-Z]{1,3}$")
_CURRENCY_SUFFIX = re.compile(r"[A-Z]{3}(?![A-Za-z])")
_DECIMAL_TAIL = re.compile(r"[.,，．٫]\s*\d+")


def plain(value: float, currency: str | None = None) -> str:
    """An amount as a person reads it — `40.8`, `40`, `12345.67`. The
    ONE spelling, because every place an amount is shown is a consent
    record or its audit trail. Pass the sign for audit lines and omit it
    when a template supplies its own.

    Never `%g`, which is six significant figures and an exponent past a
    million: it quotes a ¥12,345.67 sheet as 12345.7 and a ¥99,999.99
    one as 100000. A total the user is asked to approve must be the
    total on the screen, to the fen."""
    return (currency or "") + f"{value:.2f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class Price:
    currency: str
    amount: float


def valid_amount(value: object) -> bool:
    """A saved amount must round-trip as a finite, nonnegative price."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0 and float(plain(value)) == value
    except OverflowError:
        return False


def amount(text: str) -> float | None:
    """Accept complete prices whose cents survive storage and display."""
    if re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?", text):
        normalized = text.replace(",", "")
    elif re.fullmatch(r"(?:\d+|\d{1,3}(?:\.\d{3})+),\d{1,2}", text):
        normalized = text.replace(".", "").replace(",", ".")
    else:
        return None
    exact = Decimal(normalized)
    value = float(exact)
    if not math.isfinite(value) or Decimal(plain(value)) != exact:
        return None
    return value


def _price(match: re.Match[str]) -> Price | None:
    before = match.string[: match.start()].rstrip()
    after = match.string[match.end() :].lstrip().lstrip("(（").lstrip()
    if _CURRENCY_PREFIX.search(before) or _CURRENCY_SUFFIX.match(after):
        return None
    value = amount(match.group(1))
    if value is None:
        return None
    # OCR may alternate between the full-width and ordinary currency sign.
    return Price(unicodedata.normalize("NFKC", match[0][0]), value)


def _has_price_fragment(box: Bbox, fragments: list[tuple[Bbox, bool]]) -> bool:
    """An adjacent OCR box may hold the rest of the amount or currency."""
    for other, is_currency in fragments:
        # Allow one text height of horizontal whitespace between glyphs.
        if not same_line(box, other) or _gap(box, other) > box[3] - box[1]:
            continue
        if is_currency or other[0] > box[0]:
            return True
    return False


def _is_label_row(label: str, readings: tuple[str, ...]) -> tuple[bool, bool]:
    """(hits, exact): whether a row reads as the total label at all, and
    whether it is that label and nothing else — "Total" or "Total: $59.9",
    never "Items total $79" (a subtotal wearing the same word)."""
    if not any(label_hit(r, label) for r in readings):
        return False, False
    bare = PRICE_RE.sub("", label)
    bare = "".join(ch for ch in bare if ch.isalnum())
    return True, any("".join(ch for ch in r if ch.isalnum()) == bare for r in readings)


def _label_amount(text: str, readings: tuple[str, ...]) -> Price | None:
    """Read a price adjacent to the declared label inside one OCR row.

    A merged discount/subtotal/total row cannot be read by taking its
    first price. Require an amount immediately after the label (with
    optional spaces/colons), or a standalone price before it. Conflicting
    occurrences are ambiguous and yield no total.
    """
    amounts: set[Price] = set()
    for reading in readings:
        for label in re.finditer(re.escape(reading), text):
            after = re.sub(r"^[\s:：]+", "", text[label.end() :])
            price = PRICE_RE.match(after)
            if price and PRICE_RE.match(after[price.end() :].lstrip()):
                return None  # Two adjacent prices with no distinguishing label.
            if not after:
                before = re.sub(r"[\s:：]+$", "", text[: label.start()].lstrip())
                price = PRICE_RE.fullmatch(before)
            if price is not None:
                value = _price(price)
                if value is None:
                    return None
                amounts.add(value)
    return next(iter(amounts)) if len(amounts) == 1 else None


def declared_total(screen: Screen, readings: tuple[str, ...]) -> float | None:
    """Numeric view for callers that only need the amount."""
    price = declared_price(screen, readings)
    return price.amount if price is not None else None


def declared_price(screen: Screen, readings: tuple[str, ...]) -> Price | None:
    """The amount beside the declared total label: on the label's own
    row, else the nearest amount on a row sharing its line (OCR splits
    "Total" from its "$59.9") — never a row above or below, whatever the
    distance. A row that is the label and nothing else beats one that
    merely contains it (the payable Total over an Items total subtotal); among
    equals the lowest on screen wins (the footer); a label row with no
    amount on its line yields to the next. A priced label row must
    identify one adjacent total: ambiguity returns None immediately,
    without borrowing a price from another row. Equally close prices must
    agree; listing order and floating-point ties cannot choose a total."""
    fragments = []
    for row in screen.rows:
        text = row.label.strip()
        if row.kind != "text" or text in readings:
            continue
        is_currency = bool(_CURRENCY_PREFIX.fullmatch(text.strip("()（）")))
        if is_currency or _DECIMAL_TAIL.match(text):
            fragments.append((row.bbox, is_currency))
    priced = []
    ranked = []
    for row in screen.rows:
        if row.kind != "text":
            continue
        prices = list(PRICE_RE.finditer(row.label))
        incomplete = bool(prices) and _has_price_fragment(row.bbox, fragments)
        if prices:
            price = _price(prices[0]) if len(prices) == 1 and not incomplete else None
            priced.append((row.bbox, price))
        hits, exact = _is_label_row(row.label, readings)
        if not hits:
            continue
        c = center_of(row.bbox)
        assert c is not None  # Element bboxes are valid by construction
        ranked.append((not exact, -c[1], row, bool(prices), incomplete))
    best: tuple[bool, float] | None = None
    totals: set[Price | None] = set()
    for partial, height, row, has_price, incomplete in sorted(
        ranked, key=lambda t: t[:2]
    ):
        # Equally ranked labels must agree too, regardless of OCR order.
        if best and (
            partial != best[0] or not math.isclose(height, best[1], abs_tol=1e-9)
        ):
            break
        if has_price:
            totals.add(None if incomplete else _label_amount(row.label, readings))
        else:
            beside = [
                (_gap(row.bbox, bbox), amt)
                for bbox, amt in priced
                if same_line(row.bbox, bbox)
            ]
            if not beside:
                continue
            nearest = min(gap for gap, _ in beside)
            totals.update(
                amt for gap, amt in beside if math.isclose(gap, nearest, abs_tol=1e-9)
            )
        best = (partial, height)
    return next(iter(totals)) if len(totals) == 1 else None


def _gap(a: Bbox, b: Bbox) -> float:
    """Horizontal distance between two boxes (0 when they overlap)."""
    return max(b[0] - a[2], a[0] - b[2], 0.0)


def fire_block(
    *,
    consented: float | None,
    total_label: tuple[str, ...],
    screen: Screen,
    currency: str | None = None,
) -> str | None:
    """The fire-time predicate. `total_label` is the ask's own readings —
    the total is read at fire time exactly as it was quoted. None = pay;
    else the bare reason to block — `payment_block` prefixes the move it
    was guarding."""
    if consented is None:
        return "reached without a confirmed total"
    if not valid_amount(consented):
        return "reached with an invalid confirmed total"
    if not currency:
        return "reached without a confirmed currency"
    total = declared_price(screen, total_label)
    # Both values come directly from the same two-decimal parser (and
    # JSON preserves the consented value). A tolerance can admit a
    # one-cent change through floating-point rounding.
    if total == Price(currency, consented):
        return None
    now = plain(total.amount, total.currency) if total is not None else "no amount"
    return (
        f"sheet changed after consent: confirmed {plain(consented, currency)}, "
        f"now {now} beside {' / '.join(total_label)}"
    )


def page_block(verdict: Verdict | None, app: str) -> str | None:
    """A payment fires only off a VERIFIED own-pack page — the move
    once, a payment episode before each of its taps: the ask left the
    phone on the IM thread, and an unverified screen could satisfy the
    predicates with the conductor's own ask bubble, or with whatever a
    screen the pack never declared happens to print. None when
    `verdict` is such a page; else the bare reason — `payment_block`
    prefixes what it was guarding. (The ask itself reads its total off
    the exact waypoint before it — `AskNode.enter`.)"""
    if (
        verdict is not None
        and verdict.kind is Reading.MATCH
        and owned_by(verdict.page_id or "", app)
    ):
        return None
    return f"current screen is not a verified {app} page — money never reads or fires blind"


def payment_block(
    verdict: Verdict | None,
    screen: Screen | None,
    app: str,
    what: str,
    *,
    consented: float | None,
    total_label: tuple[str, ...],
    currency: str | None = None,
) -> str | None:
    """The one guard before anything that pays fires — a payment move
    once, a payment episode before each of its taps: the page first (a
    matching amount on a screen the pack never declared proves
    nothing), then the total against the consent. None = pay; else the
    handover reason, prefixed with `what`.

    The consent is the caller's to pass, not read here: a move reads
    the gate as it stands, an episode the amount it stashed at its
    start, so its later taps still check against the consent its first
    tap spent."""
    blocked = page_block(verdict, app)
    if blocked is None:
        assert screen is not None  # a matched verdict was read off it
        blocked = fire_block(
            consented=consented,
            total_label=total_label,
            screen=screen,
            currency=currency,
        )
    return f"{what}: {blocked}" if blocked is not None else None
