"""Check proposed taps against a playbook step's restricted controls on the current
screen.

Coordinates are normalized to the screen. A restriction's optional band applies to
both the tap center and the matching label. Within a protected band, an
unidentified target can also be refused when a label is obscured.
"""

from physiclaw.common.bbox import Bbox, center_of, inside, same_line
from physiclaw.common.listing import Element
from physiclaw.conductor.spec import match
from physiclaw.conductor.spec.pages import AnchorDecl
from physiclaw.macros.model import Macro

# Margin in normalized screen coordinates for taps just beyond a text label.
_NEAR_ENOUGH = 0.02


def _centred_in(box: Bbox, region: Bbox, *, slack: float = 0.0) -> bool:
    """Return whether the tap's center lies within the normalized region and optional
    margin.
    """
    center = center_of(box)
    return center is not None and inside(center, list(region), margin=slack)


def _control(row: Element, rows: tuple[Element, ...], band: Bbox | None) -> Bbox:
    """Estimate a control's bounds from its label, neighbors on the same row, and
    optional band.

    Allow a small margin around the label because OCR measures the text inside the
    control.
    """
    left, top, right, bottom = row.bbox
    lo, hi = (band[0], band[2]) if band is not None else (0.0, 1.0)
    for other in rows:
        if other is row:
            continue
        if not same_line(row.bbox, other.bbox):
            continue
        o_left, _, o_right, _ = other.bbox
        if o_right <= left:
            lo = max(lo, o_right)
        elif o_left >= right:
            hi = min(hi, o_left)
        # An element overlapping the label sideways (a box drawn around
        # the whole button) bounds nothing — it IS the control.
    return (
        min(left - _NEAR_ENOUGH, lo),
        top - _NEAR_ENOUGH,
        max(right + _NEAR_ENOUGH, hi),
        bottom + _NEAR_ENOUGH,
    )


def refusal(
    targets: tuple[AnchorDecl, ...], rows: tuple[Element, ...], box: Bbox
) -> str | None:
    """Return a reason to refuse the tap, or None if no declared restriction applies.

    Judge the center of the proposed box against controls identified in the current
    listing. This check does not depend on the model's name for the target.
    """
    for target in targets:
        if target.within is not None and not _centred_in(box, target.within):
            continue
        for row in match.candidate_rows(target, rows, ()):
            if _centred_in(box, _control(row, rows, target.within)):
                return f"that box presses {' / '.join(target.readings)}, not this step's to tap."
        # Glare can hide a restricted button's text. In protected bands, accept
        # taps only on boxes identified by a readable listing row.
        if target.within is not None and not _accounted(box, rows, target.within):
            return (
                f"that box is in the band {' / '.join(target.readings)} sits in, and "
                "no row of the screen reads as what it would press — scroll the "
                "row it is on higher up the screen, out of that band, or aim at "
                "a listed element."
            )
    return None


def _accounted(box: Bbox, rows: tuple[Element, ...], band: Bbox) -> bool:
    """Return whether a labeled control in the band covers the proposed tap center."""
    # `_control` widens a row sideways only, so a row whose height does
    # not reach the press cannot account for it — one pass keeps the
    # O(rows²) widening to the handful of rows at that height.
    centre = center_of(box)
    if centre is None:
        return False
    at_height = [
        row
        for row in rows
        if row.label
        and row.bbox[1] - _NEAR_ENOUGH <= centre[1] <= row.bbox[3] + _NEAR_ENOUGH
    ]
    return any(_centred_in(box, _control(row, rows, band)) for row in at_height)


def macro_refusal(
    targets: tuple[AnchorDecl, ...], rows: tuple[Element, ...], macro: Macro
) -> str | None:
    """Return the first reason to refuse a macro, or None.

    With restrictions in effect, each tap must have a fixed box and pass
    the same checks as a direct tap on the starting screen.
    """
    if not targets:
        return None
    for tap in macro.taps():
        if tap.bbox is None:
            return f"macro {macro.name!r} has an unresolved target box"
        said = refusal(targets, rows, tap.bbox)
        if said is not None:
            return f"macro {macro.name!r} taps {' / '.join(tap.label)!r} — {said}"
    return None
