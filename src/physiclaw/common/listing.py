"""Encode and parse the element listing shared by the phone server, agent, and
playbooks.

The text listing and JSON representation use the same Element type. The listing
header is also quoted in the agent instructions and the peek tool description.
"""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self, TypedDict, cast, get_args

from physiclaw.common.bbox import Bbox, format_bbox

LISTING_HEADER = 'id [kind] "label" [left,top,right,bottom] conf'


def is_header(line: str) -> bool:
    """Return whether the line is the listing header, ignoring surrounding whitespace."""
    return line.strip() == LISTING_HEADER


# Server detector settings and observation metadata use the listing's element kinds.
ElementKind = Literal["text", "icon"]
DetectionKinds = Sequence[ElementKind]
KINDS: tuple[ElementKind, ...] = get_args(ElementKind)


class ElementRecord(TypedDict):
    """One element as transmitted in the JSON listing."""

    id: int
    kind: str
    label: str
    bbox: list[float]
    conf: float


def detection_kinds(detect: DetectionKinds) -> tuple[ElementKind, ...]:
    """Snapshot a selection in canonical order. Each detector runs at most once."""
    if (
        isinstance(detect, (str, bytes, bytearray))
        or not isinstance(detect, Sequence)
        or any(kind not in KINDS for kind in detect)
    ):
        raise ValueError('detect must be an array of "text" or "icon"')
    return tuple(kind for kind in KINDS if kind in detect)


def format_row(
    id: int, kind: str, label: str, bbox: Sequence[float], conf: float
) -> str:
    """One element as a listing row: `id [kind] "label" [l,t,r,b] conf`.

    `bbox` is the 0-1 `[left, top, right, bottom]` list; coordinates
    render at 3 decimals, confidence at 2 — agent-visible bytes tests
    pin. Convenience over `Element(...).row()`, so loose arguments pass
    the same validation as every other composer path — one home for the
    grammar's rules, no back door.
    """
    return Element(
        id=id, kind=kind, label=label, bbox=cast(Bbox, tuple(bbox)), conf=conf
    ).row()


# Prefix matcher — "is this line an element row?" (either kind).
# `Screen.read` gates on it so a row-SHAPED line that fails `parse_row`
# is dropped rather than kept as matchable prose; test strategies use it
# to generate non-row lines. Derives from KINDS so it can't drift.
ROW_RE = re.compile(rf"^\d+ \[({'|'.join(KINDS)})\] ")

# All five fields, for `parse_row` — the one row parser production code
# uses. The greedy `.*` label plus a `]`-free bbox class lets a label
# carry quotes and brackets (`He said "hi" [ok]`) yet still peel off
# the trailing bbox + confidence. Derives from KINDS so a new kind
# can't be silently unparseable.
_DECODE_ROW_RE = re.compile(
    rf'^(\d+) \[({"|".join(KINDS)})\] "(.*)" \[([^\]]*)\] ([0-9.]+)\s*$'
)


@dataclass(frozen=True)
class Element:
    """A detected text label or icon with its normalized screen box and confidence.

    Coordinates are rounded to three decimal places and confidence to two so text
    and JSON representations agree. Labels occupy a single line. Icons have an
    empty label.
    """

    id: int
    kind: str
    label: str
    bbox: Bbox
    conf: float

    def __post_init__(self) -> None:
        # Reject numbers the text listing cannot round-trip.
        if not isinstance(self.id, int) or isinstance(self.id, bool) or self.id < 0:
            raise ValueError(
                f"Element: id must be a non-negative integer (got {self.id!r}) — "
                "the row grammar renders it as bare digits"
            )
        if self.kind not in KINDS:
            raise ValueError(
                f"Element: unknown kind {self.kind!r} — expected one of {KINDS}"
            )
        # `splitlines`-clean, not merely \n-free: a listing is consumed
        # line-wise, and splitlines also breaks on \x0b/\x0c/\x1c-\x1e/
        # \x85/\u2028/\u2029 — any of them would tear the row in two.
        if "".join(self.label.splitlines()) != self.label:
            raise ValueError(
                f"Element: label must be single-line (rows are lines): {self.label!r}"
            )
        if self.kind == "icon" and self.label:
            raise ValueError(
                f"Element: an icon's label must be empty (got {self.label!r}) — "
                'labelled elements are kind "text"'
            )
        if len(self.bbox) != 4:
            raise ValueError(
                "Element: bbox must be [left, top, right, bottom] "
                f"(got {list(self.bbox)!r})"
            )
        bbox = tuple(round(float(v), 3) for v in self.bbox)
        conf = float(self.conf)
        if not all(math.isfinite(v) for v in bbox):
            raise ValueError(
                f"Element: bbox coords must be finite (got {list(self.bbox)!r})"
            )
        if not (math.isfinite(conf) and conf >= 0):
            raise ValueError(
                f"Element: conf must be finite and ≥ 0 (got {self.conf!r})"
            )
        object.__setattr__(self, "bbox", bbox)
        # The row parser rejects a minus sign even on zero confidence.
        object.__setattr__(self, "conf", round(abs(conf), 2))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Self:
        """Read an element from its JSON representation. A missing or null label
        becomes empty.
        """
        return cls(
            id=d["id"],
            kind=d["kind"],
            label=d.get("label") or "",
            bbox=tuple(d["bbox"]),
            conf=d["conf"],
        )

    def to_dict(self) -> ElementRecord:
        """Return the element's JSON fields with the box coordinates in a list."""
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "bbox": list(self.bbox),
            "conf": self.conf,
        }

    def row(self) -> str:
        """Format this element as one listing row."""
        box = format_bbox(self.bbox)
        return f'{self.id} [{self.kind}] "{self.label}" {box} {self.conf:.2f}'


def parse_row(line: str) -> Element | None:
    """Return one parsed element, or None for a header, prose, or malformed row.

    Use decode_elements when a malformed listing should be an error.
    """
    m = _DECODE_ROW_RE.match(line)
    if m is None:
        return None
    try:
        # Unpacking raises ValueError on a wrong coord count, exactly
        # like a non-numeric coord or an `Element` constraint would.
        left, top, right, bottom = (float(v) for v in m.group(4).split(","))
        return Element(
            id=int(m.group(1)),
            kind=m.group(2),
            label=m.group(3),
            bbox=(left, top, right, bottom),
            conf=float(m.group(5)),
        )
    except ValueError:
        return None


def decode_elements(text: str) -> list[Element]:
    """A whole listing back to elements — the strict inverse of
    `format_elements`. The first line must be the header and every
    following non-blank line must parse as a row; anything else raises
    ValueError naming the line. For screen text that mixes rows with
    prose, use `parse_row` per line instead."""
    lines = text.splitlines()
    if not lines or not is_header(lines[0]):
        raise ValueError(
            f"decode_elements: first line must be the listing header {LISTING_HEADER!r}"
        )
    out: list[Element] = []
    for n, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue  # a trailing blank line is not a grammar violation
        el = parse_row(line)
        if el is None:
            raise ValueError(
                f"decode_elements: line {n} is not an element row: {line!r}"
            )
        out.append(el)
    return out


def format_elements(items: Iterable[Element]) -> str:
    """Human/agent-friendly element list — the header plus one row per
    element. Lives beside its inverse (`decode_elements`) so the two
    change in the same edit."""
    return "\n".join([LISTING_HEADER, *(e.row() for e in items)])


def label_hit(needle: str, label: str) -> bool:
    """The base text-match rule every listing consumer shares: substring
    for normal needles, WHOLE-label equality for single characters.
    Keyboard keys OCR as standalone one-letter elements, while a single
    char as a substring would match inside almost any label — exact
    matching is what makes letter-key anchors usable. One home (macro
    guards and the page matcher both build on it) so the two can never
    drift."""
    if len(needle) == 1:
        return label.strip() == needle
    return needle in label


@dataclass(frozen=True)
class Screen:
    """One reading of the phone screen, parsed once and asked many times.

    Built from the element listing. Three readings fall out of it, and
    the distinction is load-bearing:

    `content` is what a WHOLE-SCREEN check matches — labels only, with the
    listing's own syntax removed. Matching the raw listing meant
    `require: "conf"` hit the header on every screen and `forbid: "12"`
    tripped on the coordinate `0.128`; both directions are silent, and a
    guard that always passes reads exactly like a guard that passed.

    `rows` is what an ELEMENT-granular check matches — the parsed
    `Element` per row, so a match can be required to sit where it was
    rehearsed (macro region clauses) or learned (page anchors).

    `labels_text` is what a MODEL CALL reads — the row labels alone,
    without the plain prose a macro result puts ahead of its view."""

    text: str
    content: str
    rows: tuple[Element, ...]

    @classmethod
    def read(cls, text: str) -> "Screen":
        content: list[str] = []
        rows: list[Element] = []
        for line in text.splitlines():
            el = parse_row(line)
            if el is not None:
                content.append(el.label)
                rows.append(el)
            elif line.strip() and not is_header(line) and not ROW_RE.match(line):
                # A plain text block: keep it whole, or a check could never
                # match non-listing content. A row-SHAPED line that failed
                # `parse_row` is dropped instead — its coordinate text in the
                # haystack is the `forbid: "12"` trap `content` exists to
                # kill.
                content.append(line)
        return cls(text=text, content="\n".join(content), rows=tuple(rows))

    @property
    def labels_text(self) -> str:
        """The row labels as one block, top to bottom — what a model call
        reads (`content` keeps a result's plain prose for guards; a call
        must not)."""
        return "\n".join(self.labels)

    @property
    def labels(self) -> list[str]:
        """The non-blank row labels, top to bottom."""
        return [r.label for r in self.rows if r.label.strip()]

    @property
    def readable(self) -> bool:
        """False for a failed camera read. Every consumer must decide what
        an unreadable screen means BEFORE evaluating, because `not` is
        satisfied by an empty haystack."""
        return bool(self.text)


BLANK_SCREEN = Screen(text="", content="", rows=())


def is_screen(text: str) -> bool:
    """Whether a wire text is a screen: the listing header plus at least
    one line that parses as a real element row — a header quoted in
    prose (or a superseded labels-only stub) is not a screen."""
    return LISTING_HEADER in text and any(
        parse_row(line) is not None for line in text.splitlines()
    )
