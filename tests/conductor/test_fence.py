"""Check target restrictions on both literal and input-dependent macro taps."""

import pytest

from physiclaw.conductor.spec.fence import macro_refusal
from physiclaw.conductor.spec.pages import AnchorDecl
from physiclaw.macros.model import Macro
from physiclaw.macros.parse import parse_inline_macro


@pytest.fixture
def templated_tap() -> Macro:
    return parse_inline_macro(
        {
            "inputs": {"left": {"description": "left edge"}},
            "steps": [{"tap": "Menu", "at": ["{left}", 0, 1, 1]}],
        },
        "menu",
    )


def test_unbound_tap_is_refused_when_controls_are_restricted(
    templated_tap: Macro,
) -> None:
    refusal = macro_refusal((AnchorDecl("Pay"),), (), templated_tap)

    assert refusal is not None and "unresolved target box" in refusal


def test_unbound_tap_does_not_require_a_box_without_restrictions(
    templated_tap: Macro,
) -> None:
    assert macro_refusal((), (), templated_tap) is None


def test_literal_tap_outside_protected_band_is_allowed() -> None:
    macro = parse_inline_macro(
        {"steps": [{"tap": "Menu", "at": [0, 0, 1, 0.2]}]}, "menu"
    )
    target = AnchorDecl("Pay", within=(0, 0.8, 1, 1))

    assert macro_refusal((target,), (), macro) is None
