"""Identify incoming chat bubbles and classify replies to a playbook's approval
question.

A visible question supplies a position on the thread. Without it, only new text on
the incoming side can be attributed to the user. The newest incoming message
determines a literal reply. A later denial scan checks all new messages for a
refusal.
"""

import unicodedata
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from enum import StrEnum

from physiclaw.common.bbox import Bbox, center_of, inside
from physiclaw.common.listing import Element
from physiclaw.common.text import fold

# Which side of the thread the user's bubbles hang from, by IM app
# (the channel's folder, which its manifest's `app:` names): the box a
# narrow row's center falls in when it is theirs — ours, and the
# thread's centered time stamps, hang from the other side. Every IM we
# know puts theirs on the left, so the table holds only the exceptions
# (a right-to-left IM), and an IM it does not list reads as left.
INCOMING_LEFT: Bbox = (0.0, 0.0, 0.45, 1.0)
_INCOMING_BY_APP: dict[str, Bbox] = {}


def incoming_box(im: str) -> Bbox:
    """The user's side of the thread in IM `im` — left unless listed."""
    return _INCOMING_BY_APP.get(im, INCOMING_LEFT)


# A row narrower than this shows its side: a bubble line hangs from its
# side's edge, so a narrow one has its center well within that side's
# half — a wider line fills its bubble and reaches the same edges on
# either side, and its center says nothing.
_SIDE_LEGIBLE_W = 0.5

# The thread begins below the status bar. The clock there ticks every
# minute, so at a send's landing it is a row the baseline never held —
# read as a reply, it matches no declared word. Rows above this line
# are the phone's, never the thread's (the vision layer drops the same
# band: `core.vision.change.STATUS_BAR_FRAC`).
_STATUS_BAR_MAX_Y = 0.06

# A row is read as a piece of our own ask when this many consecutive
# characters of it occur in the ask: a shorter fragment could be
# anything, and OCR misreading a character spoils only the windows
# that cover it, so a line of any real length still reads as ours.
_OWN_FRAGMENT_MIN = 5
# The ask's last words are recognized on a row by its last characters,
# this many of them, one of which OCR may have misread.
_TAIL_CHARS = 3
# Rows of one bubble sit a line apart; bubbles sit further apart. Rows
# closer than this are one message — and the ask's band, anchored on
# lines that read as its text, extends over rows this close.
_LINE_GAP = 0.04

# A raised keyboard: a ROW of single-letter keys (this many at one
# height), and everything from this far above the topmost key row down
# — the predictive bar one line above the keys, the input bar above
# that — is keyboard, not thread. A lone letter (the bar's "I") is not
# a row, so it never sets the floor.
_KEY_ROW_MIN = 5
_KEY_ROW_SPREAD = 0.015
_KEYBOARD_GAP = 0.12

# Stripped from both ends: punctuation, symbols, and a dangling
# combining mark (what a stray ¨ leaves behind once its space is gone).
EDGE_CATEGORIES = ("P", "S", "M")


def normalize(text: str) -> str:
    """The comparison space for whole-message matching: NFKC (folds
    full-width forms), casefold, ALL whitespace removed, punctuation and
    symbols stripped from both ends (。！!?～ and friends — a trailing
    exclamation mark must not defeat "ok"). Idempotent: a word stored
    normalized at parse reads back equal to itself."""
    t = fold(text)
    start, end = 0, len(t)
    while start < end and unicodedata.category(t[start])[0] in EDGE_CATEGORIES:
        start += 1
    while end > start and unicodedata.category(t[end - 1])[0] in EDGE_CATEGORIES:
        end -= 1
    return t[start:end]


class Answer(StrEnum):
    """What a reply reads as against the ask's own words."""

    CONFIRM = "confirm"
    DENY = "deny"


def classify(text: str, yes: AbstractSet[str], no: AbstractSet[str]) -> Answer | None:
    """Match the entire normalized message against the ask's normalized reply words.

    Return a confirmation, denial, or None for an empty or unrecognized reply.
    """
    norm = normalize(text)
    if not norm:
        return None
    if norm in no:
        return Answer.DENY
    if norm in yes:
        return Answer.CONFIRM
    return None


def classify_all(
    messages: Sequence[str], yes: AbstractSet[str], no: AbstractSet[str]
) -> Answer | None:
    """Classify only the newest message in screen order. An empty list or unmatched
    newest reply gives None.
    """
    if not messages:
        return None
    return classify(messages[-1], yes, no)


def any_deny(
    messages: Iterable[str], yes: AbstractSet[str], no: AbstractSet[str]
) -> bool:
    """Return whether any message matches a denial, even if a newer message follows it."""
    return any(classify(m, yes, no) is Answer.DENY for m in messages)


def keyboard_top(rows: tuple[Element, ...]) -> float | None:
    """Where the raised keyboard begins — the y above which the thread
    ends — or None when no keyboard shows. Recognized by its shape: a
    row of single-letter keys at one height."""
    keys = sorted(
        c[1]
        for row in rows
        if _is_letter(row.label) and (c := center_of(row.bbox)) is not None
    )
    for y in keys:
        if sum(1 for k in keys if abs(k - y) <= _KEY_ROW_SPREAD) >= _KEY_ROW_MIN:
            return y - _KEYBOARD_GAP
    return None


def _is_letter(label: str) -> bool:
    """A lone ASCII letter: a keyboard key, or an avatar doodle OCR'd —
    never a message."""
    label = label.strip()
    return len(label) == 1 and label.isascii() and label.isalpha()


class Side(StrEnum):
    """Which side of the thread a row hangs from."""

    THEIRS = "theirs"
    OURS = "ours"


def side_of(row: Element, incoming: Bbox) -> Side | None:
    """The side a row hangs from — its center in the IM's incoming box
    or not — or None when the row is too wide to show one
    (`_SIDE_LEGIBLE_W`)."""
    left, _, right, _ = row.bbox
    if right - left >= _SIDE_LEGIBLE_W:
        return None
    c = center_of(row.bbox)
    if c is None:
        return None
    return Side.THEIRS if inside(c, incoming, margin=0.0) else Side.OURS


def ask_band(
    rows: tuple[Element, ...], own_text: str, *, incoming: Bbox
) -> tuple[float, float] | None:
    """Return the normalized vertical span occupied by the sent question, or None if
    it cannot be located.

    Anchor on the last matching row that could be ours and include adjacent lines
    from the same message. If its ending is unreadable, reserve the following close
    row so a fragment of the question cannot be taken as a reply.
    """
    own = normalize(own_text)
    if not own:
        return None
    lines = sorted(
        (c[1], normalize(row.label), side_of(row, incoming))
        for row in rows
        if row.label.strip() and (c := center_of(row.bbox)) is not None
    )
    anchors = [
        y for y, label, side in lines if side is not Side.THEIRS and _is_own(label, own)
    ]
    if not anchors:
        return None
    bottom = top = anchors[-1]
    for y, label, _ in reversed(lines):
        if y >= top:
            continue
        if top - y > _LINE_GAP:
            break
        if label and (label in own or _is_own(label, own)):
            top = y  # a piece of the ask, however short, or an anchor's worth
    complete = any(_ends_ask(label, own) for y, label, _ in lines if top <= y <= bottom)
    if not complete:
        tail = next(((y, label) for y, label, _ in lines if y > bottom), None)
        if tail is not None and tail[0] - bottom <= _LINE_GAP:
            bottom = tail[0]
    return (top, bottom)


def _is_own(label: str, own: str) -> bool:
    """Whether a row (normalized) reads as a piece of our own text: the
    whole ask in the row, or `_OWN_FRAGMENT_MIN` consecutive characters
    of the row found in the ask."""
    if own in label:
        return True
    return any(
        label[i : i + _OWN_FRAGMENT_MIN] in own
        for i in range(len(label) - _OWN_FRAGMENT_MIN + 1)
    )


def _ends_ask(label: str, own: str) -> bool:
    """Whether a row (normalized) carries the ask's last words: the
    whole ask, or the ask's last `_TAIL_CHARS` characters at its end
    with at most one misread."""
    if not label:
        return False
    if own in label or own.endswith(label):
        return True
    if len(label) < _TAIL_CHARS or len(own) < _TAIL_CHARS:
        return False
    tail, want = label[-_TAIL_CHARS:], own[-_TAIL_CHARS:]
    return sum(a != b for a, b in zip(tail, want, strict=True)) <= 1


def read_incoming(
    rows: tuple[Element, ...],
    baseline: AbstractSet[str],
    own_text: str,
    *,
    after_ask: bool = True,
    incoming: Bbox,
) -> tuple[list[str], bool]:
    """Return new incoming message text in screen order and whether the sent question
    was located.

    When the question is visible, rows below it may be new even if their text
    occurred before. Without that position, require a row on the incoming side with
    text absent from the baseline. The denial scan uses the baseline and excludes
    the question itself. Keyboard and status rows are ignored.
    """
    floor = keyboard_top(rows)
    if floor is not None:
        rows = tuple(
            r for r in rows if (c := center_of(r.bbox)) is not None and c[1] < floor
        )
    band = ask_band(rows, own_text, incoming=incoming)
    out: list[tuple[float, str]] = []
    for row in rows:
        label = row.label.strip()
        if not label or _is_letter(label):
            continue
        c = center_of(row.bbox)
        if c is None or c[1] < _STATUS_BAR_MAX_Y:
            continue  # the status bar: the phone's rows, never the thread's
        if band is not None and after_ask:
            if c[1] > band[1] and side_of(row, incoming) is not Side.OURS:
                out.append((c[1], label))  # below our ask: newer by construction
            continue
        if band is not None and band[0] <= c[1] <= band[1]:
            continue  # the sweep: the just-sent ask's own band
        # No position to stand on: only a row that shows the user's side
        # is a candidate — a wide row could be a line of our own bubble
        # that OCR read differently than the baseline holds, and read as
        # the user's it would re-plan the errand from our own words.
        if side_of(row, incoming) is Side.THEIRS and label not in baseline:
            out.append((c[1], label))
    # Screen order top to bottom is thread order oldest to newest — the
    # last one is the answer. A bubble's rows are one message: the
    # whole-message rule must see "two bags then, ok" whole, not its last line.
    return _bubbles(sorted(out, key=lambda x: x[0])), band is not None


def _bubbles(rows: list[tuple[float, str]]) -> list[str]:
    out: list[str] = []
    last_y: float | None = None
    for y, label in rows:
        if last_y is not None and y - last_y < _LINE_GAP:
            out[-1] = f"{out[-1]} {label}"
        else:
            out.append(label)
        last_y = y
    return out
