"""Validate bounding boxes and compare geometry in normalized phone screen
coordinates.

Boxes use left, top, right, bottom order. Zero and one are the screen edges on each
axis.
"""

import math
from collections.abc import Iterable, Sequence
from typing import cast, overload

Bbox = tuple[float, float, float, float]

# Macro checks and page anchors accept the same named screen regions.
BANDS: dict[str, Bbox] = {
    "top": (0.0, 0.0, 1.0, 0.25),
    "bottom": (0.0, 0.75, 1.0, 1.0),
    "left": (0.0, 0.0, 0.3, 1.0),
    "right": (0.7, 0.0, 1.0, 1.0),
}


@overload
def validate_bbox[Box: Sequence[float]](bbox: Box) -> Box: ...


@overload
def validate_bbox(bbox: object) -> Sequence[float]: ...


def validate_bbox(bbox: object) -> Sequence[float]:
    """Return the original list or tuple, or raise ValueError for an invalid box.

    Report the first failure, checking shape, coordinate type, range and
    edge ordering in that order.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox: must be [left, top, right, bottom]; got {bbox!r}")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox):
        raise ValueError(f"bbox: each coord must be a number; got {bbox!r}")
    left, top, right, bottom = bbox
    if any(not 0 <= v <= 1 for v in bbox):
        raise ValueError(
            f"bbox: each coord must be in [0, 1]; got [{left}, {top}, {right}, {bottom}]"
        )
    if left >= right or top >= bottom:
        raise ValueError(
            f"bbox: left < right, top < bottom; got [{left}, {top}, {right}, {bottom}]"
        )
    return bbox


def bbox_on_screen(bbox: object) -> bool:
    """Return whether the input is a valid normalized screen box."""
    try:
        validate_bbox(bbox)
        return True
    except ValueError:
        return False


def format_bbox(bbox: Sequence[float]) -> str:
    """Format the four coordinates to three decimal places in screen-listing order."""
    return "[" + ",".join(f"{float(v):.3f}" for v in bbox) + "]"


def parse_box(value: object) -> Bbox:
    """Return a validated normalized screen box as a tuple of floats. Invalid boxes
    raise ValueError.
    """
    left, top, right, bottom = (float(v) for v in validate_bbox(value))
    return (left, top, right, bottom)


def parse_within(value: object) -> Bbox:
    """Return the normalized box for a named screen band or an explicit box. Invalid
    regions raise ValueError.
    """
    if isinstance(value, str):
        if value not in BANDS:
            raise ValueError(
                f"must be one of {', '.join(BANDS)} or a [left, top, right, bottom] box"
            )
        return BANDS[value]
    return parse_box(value)


def center_of(bbox: object) -> tuple[float, float] | None:
    """Center of four finite coordinates; None on malformed input."""
    try:
        # Iteration also accepts sequences that only implement __getitem__.
        left, top, right, bottom = (float(v) for v in cast(Iterable[float | str], bbox))
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (left, top, right, bottom)):
        return None
    x_sum, y_sum = left + right, top + bottom
    # Halve first only when the sum overflows; always halving first would
    # instead lose the smallest subnormal coordinates to underflow.
    return (
        x_sum / 2 if math.isfinite(x_sum) else left / 2 + right / 2,
        y_sum / 2 if math.isfinite(y_sum) else top / 2 + bottom / 2,
    )


def near(a: tuple[float, float], b: tuple[float, float], *, tolerance: float) -> bool:
    """True if two points are within `tolerance` of each other (L∞)."""
    return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance


def same_line(a: Bbox, b: Bbox) -> bool:
    """Return whether the boxes overlap vertically. Edges that only touch do not
    overlap.
    """
    return a[1] < b[3] and b[1] < a[3]


def inside(
    center: tuple[float, float], bbox: Sequence[float], *, margin: float
) -> bool:
    """Return whether the point lies within the box, including its edges, after
    applying the margin to each side.
    """
    left, top, right, bottom = bbox
    return (
        left - margin <= center[0] <= right + margin
        and top - margin <= center[1] <= bottom + margin
    )
