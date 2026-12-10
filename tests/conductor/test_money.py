"""Tests for `physiclaw.conductor.walk.money` — the declared total, the
fire-time predicates, and the one payment guard, pure arithmetic over a
screen."""

from __future__ import annotations

import pytest

from physiclaw.conductor.spec.match import Reading, Verdict
from physiclaw.conductor.walk import money
from tests.conductor.conductor_fakes import make_screen

_ON_SHEET = Verdict(Reading.MATCH, "shop.sheet", 0.0, "3/3 anchors")


def test_declared_total_reads_the_label_row_itself() -> None:
    screen = make_screen(("原价 ¥79", 0.5, 0.4), ("合计: ¥59.9", 0.5, 0.9))

    assert money.declared_total(screen, ("合计",)) == 59.9


@pytest.mark.parametrize(
    ("text", "label"),
    [("已优惠 ¥10 合计 ¥59.9", "合计"), ("商品合计 ¥79 实付 ¥59.9", "实付")],
)
def test_declared_total_reads_the_price_after_its_label(text, label) -> None:
    screen = make_screen((text, 0.5, 0.9))

    total = money.declared_total(screen, (label,))

    assert total == 59.9


def test_declared_total_does_not_borrow_a_price_before_its_label() -> None:
    screen = make_screen(("已优惠 ¥10 合计", 0.5, 0.9))

    total = money.declared_total(screen, ("合计",))

    assert total is None


def test_declared_total_accepts_a_standalone_price_before_its_label() -> None:
    screen = make_screen(("¥59.9 合计", 0.5, 0.9))

    total = money.declared_total(screen, ("合计",))

    assert total == 59.9


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Total\u00a0$59.90", "Total"),
        ("合计\u3000¥59.90", "合计"),
        ("$59.90\u00a0Total", "Total"),
    ],
)
def test_declared_total_accepts_unicode_whitespace(text, label) -> None:
    screen = make_screen((text, 0.5, 0.9))

    total = money.declared_total(screen, (label,))

    assert total == 59.9


def test_declared_total_rejects_conflicting_labels_in_a_merged_row() -> None:
    screen = make_screen(("商品合计 ¥79 合计 ¥59.9", 0.5, 0.9))

    total = money.declared_total(screen, ("合计",))

    assert total is None


def test_declared_total_rejects_an_unlabelled_row_with_multiple_prices() -> None:
    screen = make_screen(("合计", 0.2, 0.9), ("¥59.9 ¥79", 0.4, 0.9))

    total = money.declared_total(screen, ("合计",))

    assert total is None


@pytest.mark.parametrize(
    ("consented", "current"),
    [(59.9, "59.89"), (59.9, "59.91"), (45.0, "45.01"), (45.0, "44.99")],
)
def test_fire_block_rejects_a_one_cent_change(consented, current) -> None:
    screen = make_screen((f"合计 ¥{current}", 0.5, 0.9))

    blocked = money.fire_block(
        consented=consented, currency="¥", total_label=("合计",), screen=screen
    )

    assert blocked is not None and "sheet changed after consent" in blocked


def test_declared_total_joins_a_split_row_on_the_same_line() -> None:
    # OCR split the footer: "合计" and its amount sit side by side.
    screen = make_screen(("合计", 0.2, 0.9), ("¥59.9", 0.3, 0.9), ("¥79", 0.5, 0.2))

    assert money.declared_total(screen, ("合计",)) == 59.9


def test_declared_total_ignores_a_far_amount() -> None:
    screen = make_screen(("合计", 0.2, 0.9), ("¥79", 0.8, 0.2))

    assert money.declared_total(screen, ("合计",)) is None


def test_declared_total_never_reads_a_row_above_the_bare_label() -> None:
    # The rig's Taobao order sheet, 2026-09-03: the pay button reads the
    # exact label 免密支付 with no price on its line, and a 顺手买 add-on
    # (¥15.80) sits a hand above it — closer than the 实付 row at the
    # top. The quoted total is the 实付 row's, never the add-on's.
    sheet = make_screen(
        ("实付￥24.75 优惠前￥45", 0.55, 0.245),
        ("五常大米5kg真空锁鲜 每千克￥4.95", 0.42, 0.42),
        ("顺手买·天猫维达集团旗舰店", 0.27, 0.655),
        ("￥15.80￥49.90", 0.44, 0.77),
        ("免密支付", 0.50, 0.935),
    )

    assert money.declared_total(sheet, ("实付", "免密支付", "优惠后")) == 24.75


@pytest.mark.parametrize("text", ["24.751", "19,9999", "1,23,45", "1 234", "19..99"])
def test_declared_total_rejects_ambiguous_prices_without_reading_a_prefix(text) -> None:
    screen = make_screen((f"实付 ￥{text}", 0.5, 0.9))

    assert money.declared_total(screen, ("实付",)) is None


@pytest.mark.parametrize(
    "text, expected", [("19,99", 19.99), ("19,9", 19.9), ("1.234,56", 1234.56)]
)
def test_decimal_comma_quotes_the_whole_price(text, expected) -> None:
    screen = make_screen((f"Total €{text}", 0.5, 0.9))
    assert money.declared_price(screen, ("Total",)) == money.Price("€", expected)


@pytest.mark.parametrize(
    "labels",
    [("Total $45", "Total ¥45"), ("Total ¥45", "Total $45"), ("Total ¥45 $45",)],
)
def test_conflicting_currencies_cannot_be_resolved_by_listing_order(labels) -> None:
    screen = make_screen(*[(label, 0.5, 0.9) for label in labels])
    assert money.declared_price(screen, ("Total",)) is None


def test_a_missing_currency_never_authorizes_a_payment() -> None:
    screen = make_screen(("Total $45", 0.5, 0.9))
    assert money.fire_block(consented=45, total_label=("Total",), screen=screen)


@pytest.mark.parametrize(
    "labels",
    [
        ("Total $45 USD",),
        ("Total $45 CAD",),
        ("Total $45 (AUD)",),
        ("Total", "US$45"),
        ("Total", "CA$45"),
        ("Total", "US", "$45"),
        ("Total $45", "CAD"),
        ("Total $45", ".99"),
        ("Total $45", ".01"),
        ("Total", "$45", ",99"),
    ],
)
def test_an_incomplete_or_qualified_price_cannot_authorize_an_unqualified_total(
    labels,
) -> None:
    screen = make_screen(
        *[(label, 0.2 + 0.11 * i, 0.9) for i, label in enumerate(labels)]
    )

    assert money.declared_price(screen, ("Total",)) is None
    assert money.fire_block(
        consented=45, currency="$", total_label=("Total",), screen=screen
    )


def test_ignore_unrelated_price_fragments_and_keep_localized_text() -> None:
    screen = make_screen(
        ("Total $45 including tax", 0.3, 0.9),
        (".99", 0.4, 0.8),
        (",90", 0.8, 0.9),
        ("CAD", 0.3, 0.4),
    )
    assert money.declared_price(screen, ("Total",)) == money.Price("$", 45)
    split = make_screen(("PAY", 0.2, 0.9), ("$45", 0.3, 0.9))
    assert money.declared_price(split, ("PAY",)) == money.Price("$", 45)


def test_declared_total_takes_the_nearest_amount_on_the_line() -> None:
    # OCR split the label from its amount, and the struck-through
    # original price shares the line further right: the amount beside
    # the label is the nearest one, not the first in listing order.
    sheet = make_screen(
        ("优惠前￥62.5", 0.62, 0.27),
        ("实付", 0.20, 0.27),
        ("￥50", 0.33, 0.27),
    )

    assert money.declared_total(sheet, ("实付",)) == 50


def test_declared_total_needs_the_label() -> None:
    screen = make_screen(("¥45", 0.5, 0.5))

    assert money.declared_total(screen, ("合计", "总计")) is None
    assert (
        money.declared_total(make_screen(("总计 ¥45", 0.5, 0.5)), ("合计", "总计"))
        == 45
    )


def test_fire_block_requires_consent_then_the_quoted_total() -> None:
    sheet = make_screen(("合计 ¥45", 0.5, 0.9))
    label = ("合计",)

    assert "without a confirmed total" in (
        money.fire_block(consented=None, currency="¥", total_label=label, screen=sheet)
        or ""
    )
    assert (
        money.fire_block(consented=45.0, currency="¥", total_label=label, screen=sheet)
        is None
    )
    changed = make_screen(("合计 ¥60", 0.5, 0.9))
    assert "now ¥60 beside 合计" in (
        money.fire_block(
            consented=45.0, currency="¥", total_label=label, screen=changed
        )
        or ""
    )
    gone = make_screen(("提交订单", 0.5, 0.9))
    assert "no amount beside 合计" in (
        money.fire_block(consented=45.0, currency="¥", total_label=label, screen=gone)
        or ""
    )


def test_fire_block_reads_only_the_declared_total() -> None:
    # A promo card mid-page read ￥45 when the ask quoted the sheet and
    # ￥46 at the tap — one OCR digit on a card that is not the order. The
    # walk knows money only where the pack says the total is read.
    label = ("合计",)
    flickered = make_screen(("￥46¥0.99", 0.5, 0.63), ("合计：￥11.7", 0.6, 0.92))

    assert (
        money.fire_block(
            consented=11.7, currency="¥", total_label=label, screen=flickered
        )
        is None
    )
    repriced = make_screen(("￥45¥0.99", 0.5, 0.63), ("合计：￥46", 0.6, 0.92))
    assert "now ¥46" in (
        money.fire_block(
            consented=11.7, currency="¥", total_label=label, screen=repriced
        )
        or ""
    )


def test_declared_total_reads_thousands_separators() -> None:
    sheet = make_screen(("合计 ¥1,234.56", 0.5, 0.9), ("¥12", 0.5, 0.3))

    assert money.declared_total(sheet, ("合计",)) == 1234.56


@pytest.mark.parametrize("price", ["9" * 400, "9007199254740993", "100000000000000.01"])
def test_total_that_cannot_preserve_its_cents_is_unreadable(price) -> None:
    sheet = make_screen((f"合计 ¥{price}", 0.5, 0.9))

    assert money.declared_total(sheet, ("合计",)) is None


def test_infinite_consent_cannot_authorize_an_overflowing_total() -> None:
    sheet = make_screen((f"合计 ¥{'9' * 400}", 0.5, 0.9))

    assert money.fire_block(
        consented=float("inf"), currency="¥", total_label=("合计",), screen=sheet
    )


@pytest.mark.parametrize(
    "price", ["9" * 400, "100000000000000.01", "1,23,45", "50 ¥70"]
)
def test_unreadable_split_total_cannot_borrow_a_farther_price(price) -> None:
    sheet = make_screen(("合计", 0.2, 0.9), (f"¥{price}", 0.4, 0.9), ("¥45", 0.8, 0.9))

    assert money.declared_total(sheet, ("合计",)) is None
    assert money.fire_block(
        consented=45, currency="¥", total_label=("合计",), screen=sheet
    )


@pytest.mark.parametrize(
    ("prices", "expected"),
    [
        (("¥40", "¥60"), None),
        (("¥60", "¥40"), None),
        (("¥40", "¥40.00"), 40),
        (("¥100000000000000.01", "¥45"), None),
        (("¥45", "¥100000000000000.01"), None),
        (("$45", "¥45"), None),
    ],
)
def test_equally_near_prices_must_agree_on_a_readable_total(prices, expected) -> None:
    sheet = make_screen(
        ("合计", 0.5, 0.9), (prices[0], 0.3, 0.9), (prices[1], 0.7, 0.9)
    )

    assert money.declared_total(sheet, ("合计",)) == expected


def test_declared_total_prefers_the_exact_label_and_the_footer() -> None:
    # "商品合计" is a subtotal wearing the total's characters; the payable
    # total is the bare label, and among bare labels the lowest row.
    sheet = make_screen(
        ("商品合计 ¥79", 0.5, 0.3), ("合计: ¥59.9", 0.5, 0.9), ("合计 ¥10", 0.5, 0.2)
    )

    assert money.declared_total(sheet, ("合计",)) == 59.9


@pytest.mark.parametrize(
    ("verdict", "displayed", "consented", "expected"),
    [
        (_ON_SHEET, 45, 45.0, None),
        (
            Verdict(Reading.UNKNOWN, None, 0.0, "no page"),
            45,
            45.0,
            "move 'pay': current screen is not a verified shop page"
            " — money never reads or fires blind",
        ),
        (
            _ON_SHEET,
            60,
            45.0,
            "move 'pay': sheet changed after consent: confirmed ¥45, now ¥60 beside 合计",
        ),
        (_ON_SHEET, 45, None, "move 'pay': reached without a confirmed total"),
    ],
    ids=["confirmed", "unverified-page", "changed-total", "no-consent"],
)
def test_payment_block(verdict, displayed, consented, expected) -> None:
    sheet = make_screen((f"合计 ¥{displayed}", 0.5, 0.9))
    assert (
        money.payment_block(
            verdict,
            sheet,
            "shop",
            "move 'pay'",
            consented=consented,
            currency="¥",
            total_label=("合计",),
        )
        == expected
    )
