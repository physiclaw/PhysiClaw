"""Locate digits on the iPhone passcode keypad from OCR results."""

from collections.abc import Sequence
from itertools import combinations
from typing import TypedDict

from physiclaw.common.bbox import bbox_on_screen

# Zero-based row and column for each digit.
_NUMPAD_GRID = {
    "1": (0, 0),
    "2": (0, 1),
    "3": (0, 2),
    "4": (1, 0),
    "5": (1, 1),
    "6": (1, 2),
    "7": (2, 0),
    "8": (2, 1),
    "9": (2, 2),
    "0": (3, 1),
}

# A single digit from OCR is insufficient to identify the keypad.
NUMPAD_MIN_DIGITS = 2


def _infer_box(
    digit: str, first: tuple[str, list[float]], second: tuple[str, list[float]]
) -> list[float] | None:
    """Estimate a digit's box using two keys in different rows and columns."""
    key_a, box_a = first
    key_b, box_b = second
    row_a, col_a = _NUMPAD_GRID[key_a]
    row_b, col_b = _NUMPAD_GRID[key_b]
    if row_a == row_b or col_a == col_b:
        return None

    left, top, right, bottom = box_a
    x_a, y_a = (left + right) / 2, (top + bottom) / 2
    x_b, y_b = (box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2
    col_step = (x_a - x_b) / (col_a - col_b)
    row_step = (y_a - y_b) / (row_a - row_b)
    if col_step <= 0 or row_step <= 0:
        return None

    row, col = _NUMPAD_GRID[digit]
    x = x_a - col_a * col_step + col * col_step
    y = y_a - row_a * row_step + row * row_step
    half_width, half_height = (right - left) / 2, (bottom - top) / 2
    box = [x - half_width, y - half_height, x + half_width, y + half_height]
    return box if bbox_on_screen(box) else None


class KeypadLabel(TypedDict):
    label: str
    bbox: list[float]


def find_numpad_digit(
    elements: Sequence[KeypadLabel], digit: str
) -> list[float] | None:
    """Return the digit's normalized screen box, or None if it cannot be located.

    Require two distinct digits in the keypad area. Prefer the observed box.
    If the digit is missing, infer its box from keys in different rows and
    columns and check that the box fits on screen.
    """
    if digit not in _NUMPAD_GRID:
        return None
    boxes: dict[str, list[float]] = {}
    for element in elements:
        label = element["label"].strip()
        if label not in _NUMPAD_GRID:
            continue
        box = element["bbox"]
        if bbox_on_screen(box) and box[1] >= 0.2 and box[3] <= 0.8:
            boxes[label] = box

    if len(boxes) < NUMPAD_MIN_DIGITS:
        return None
    if digit in boxes:
        return boxes[digit]

    for first, second in combinations(boxes.items(), 2):
        inferred = _infer_box(digit, first, second)
        if inferred is not None:
            return inferred
    return None
