"""Passcode digit detection from normalized OCR boxes."""

import pytest

from physiclaw.core.vision.keypad import KeypadLabel, find_numpad_digit


def _pad_element(digit: str, x: float, y: float) -> KeypadLabel:
    half = 0.05
    return {"label": digit, "bbox": [x - half, y - half, x + half, y + half]}


def test_direct_match_returns_the_latest_observed_box() -> None:
    latest = _pad_element("5", 0.5, 0.5)
    elements = [_pad_element("5", 0.4, 0.4), _pad_element("1", 0.3, 0.3), latest]

    assert find_numpad_digit(elements, "5") is latest["bbox"]


def test_find_numpad_digit_rejects_a_lone_digit() -> None:
    assert find_numpad_digit([_pad_element("1", 0.3, 0.4)], "1") is None


def test_find_numpad_digit_returns_none_when_no_digits_visible() -> None:
    assert find_numpad_digit([], "5") is None


@pytest.mark.parametrize(
    "digit,expected", [("5", [0.45, 0.35, 0.55, 0.45]), ("0", [0.45, 0.55, 0.55, 0.65])]
)
def test_infers_digit_from_two_diagonal_keys(digit: str, expected: list[float]) -> None:
    elements = [_pad_element("1", 0.3, 0.3), _pad_element("9", 0.7, 0.5)]

    assert find_numpad_digit(elements, digit) == pytest.approx(expected)


@pytest.mark.parametrize("y", [0.1, 0.9])
def test_find_numpad_digit_skips_elements_outside_keypad_y_band(y: float) -> None:
    elements = [_pad_element("5", 0.5, y), _pad_element("1", 0.3, 0.3)]

    assert find_numpad_digit(elements, "5") is None


@pytest.mark.parametrize("other, x, y", [("3", 0.70, 0.30), ("7", 0.30, 0.50)])
def test_find_numpad_digit_skips_two_keys_on_same_row_or_column(
    other: str, x: float, y: float
) -> None:
    elements = [
        _pad_element("1", 0.30, 0.30),
        _pad_element(other, x, y),
    ]

    assert find_numpad_digit(elements, "5") is None


@pytest.mark.parametrize("label", ["²", "١", "１"])
def test_find_numpad_digit_unsupported_unicode_does_not_form_keypad(label):
    elements = [_pad_element(label, 0.3, 0.3), _pad_element("5", 0.5, 0.5)]

    result = find_numpad_digit(elements, "1")

    assert result is None


@pytest.mark.parametrize("target", ["x", "١", ""])
def test_find_numpad_digit_unsupported_target_returns_none(target):
    elements = [_pad_element("1", 0.3, 0.3), _pad_element("9", 0.7, 0.5)]

    result = find_numpad_digit(elements, target)

    assert result is None


@pytest.mark.parametrize(
    "first,second",
    [
        ((0.25, 0.35), (0.5, 0.5)),
        ((0.5, 0.35), (0.5, 0.5)),
        ((0.7, 0.5), (0.5, 0.35)),
        ((0.7, 0.5), (0.5, 0.5)),
    ],
)
def test_find_numpad_digit_rejects_reversed_or_zero_spacing(first, second):
    elements = [_pad_element("3", *first), _pad_element("5", *second)]

    result = find_numpad_digit(elements, "1")

    assert result is None


def test_find_numpad_digit_continues_after_invalid_pair():
    elements = [
        _pad_element("3", 0.1, 0.35),
        _pad_element("5", 0.5, 0.45),
        _pad_element("9", 0.7, 0.55),
    ]

    result = find_numpad_digit(elements, "1")

    assert result == pytest.approx([0.25, 0.3, 0.35, 0.4])


def test_find_numpad_digit_rejects_offscreen_inferred_box():
    elements = [_pad_element("5", 0.2, 0.4), _pad_element("9", 0.7, 0.6)]

    result = find_numpad_digit(elements, "1")

    assert result is None
