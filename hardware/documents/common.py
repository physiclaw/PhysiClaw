"""Shared localization, typography, table grouping and HTML output."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from datetime import date
from itertools import groupby
from pathlib import Path

from hardware.documents import BuildError
from hardware.port.filesystem import require_local_directory, staged_file

MANUAL_VERSION_FILE = Path(__file__).resolve().parent / "MANUAL_VERSION"

# The <html lang> attribute value per language.
HTML_LANG = {"en": "en", "zh": "zh-Hans"}

URL_MARK = "PhysiClaw.ai"  # masthead mark, never localized.


type LocalizedText = str | Mapping[str, str | None]


def write_html(path: Path, markup: str) -> None:
    """Publish a complete document without writing through an old file link."""
    require_local_directory(path.parent)
    with staged_file(path) as staged:
        staged.write_text(markup, encoding="utf-8", newline="\n")


def loc(value: LocalizedText, lang: str) -> str:
    """Resolve a localized value.

    Localized text is ``{"en": ..., "zh": ...}``; this returns the requested
    language, falling back to English when the translation is empty. Plain
    strings (specs, ids, URLs) pass straight through. Localized strings are
    trusted HTML and are emitted raw — the source embeds inline ``<span>``/``<a>``.
    """
    if isinstance(value, str):
        return value
    return value.get(lang) or value.get("en") or ""


# Typography the content files cannot express, applied to text nodes only so
# attributes and inline CSS are never touched.
_TEXT_NODE = re.compile(r">([^<]*)<")
# A quantity with a unit symbol is wrapped so the stylesheet can exempt it from
# capitals ("18 mm", not "18 MM"); listed are the symbols with a lower-case letter.
_UNIT_QUANTITY = re.compile(r"\d+(?:\.\d+)? (?:mm|cm|m|µm|ms|Hz|kHz|kg|g|mA|mAh)\b")
# A number stays on one line with the word after it ("2 mm", "4 screws").
_QUANTITY_GAP = re.compile(r"(?<=\d) (?=[^\W\d_]|°)")


def _typeset(text: str) -> str:
    text = _UNIT_QUANTITY.sub(r'<span class="unit">\g<0></span>', text)
    return _QUANTITY_GAP.sub("\u00a0", text)


def typeset_quantities(markup: str) -> str:
    """``markup`` with every quantity typeset. Pass the body markup, not a
    whole document: a ``<style>`` or ``<script>`` block would be rewritten."""
    return _TEXT_NODE.sub(lambda m: f">{_typeset(m.group(1))}<", markup)


def manual_version() -> str:
    """Read the shared date for manual covers, drawings and sourcing guides."""
    try:
        version = MANUAL_VERSION_FILE.read_text(encoding="utf-8").strip()
        if date.fromisoformat(version).isoformat() != version:
            raise ValueError
    except OSError as exc:
        raise BuildError(f"Cannot read {MANUAL_VERSION_FILE}: {exc}") from exc
    except ValueError as exc:
        raise BuildError("MANUAL_VERSION must be a date in YYYY-MM-DD format") from exc
    return version


def _rowspans[T](rows: Iterable[T], key: Callable[[T], object]) -> list[int]:
    """For consecutive rows sharing ``key``, return the group size at each
    group's first row and 0 at the rest — i.e. the rowspan to emit (or skip)."""
    spans = []
    for _, group in groupby(rows, key):
        count = sum(1 for _ in group)
        spans.extend([count] + [0] * (count - 1))
    return spans
