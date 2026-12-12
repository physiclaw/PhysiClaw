"""Read and write labeled screen listings for offline page matching."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from physiclaw.common.listing import Screen, is_screen
from physiclaw.common.text import iter_jsonl, load_json, read_text, write_text

UNLABELED = "?"


@dataclass(frozen=True)
class CorpusItem:
    label: str
    listing: str


def session_listings(session_dir: Path, *, deduplicate: bool = True) -> list[str]:
    """Return recorded screen listings in execution order, retaining only the first
    copy by default.

    A missing event log raises FileNotFoundError. With deduplication disabled, an
    empty sequence raises ValueError because it cannot drive a replay.
    """
    events = session_dir / "events.jsonl"
    if not events.is_file():
        raise FileNotFoundError(f"no events.jsonl for session {session_dir.name!r}")
    screens = _screens(_result_texts(events), deduplicate=deduplicate)
    if not screens and not deduplicate:
        raise ValueError(
            "session has no ordered tool results; replay with --listing files instead"
        )
    return screens


def _screens(texts: Iterable[str], *, deduplicate: bool = True) -> list[str]:
    """The screens among `texts`, optionally unique in first-seen order."""
    seen: set[str] = set()
    screens = []
    for text in texts:
        if (not deduplicate or text not in seen) and is_screen(text):
            if deduplicate:
                seen.add(text)
            screens.append(text)
    return screens


def _result_texts(path: Path) -> Iterator[str]:
    """The `text` of every `tool_result` event in an events.jsonl."""
    for rec in iter_jsonl(path, '"tool_result"'):
        text = rec.get("text")
        if rec.get("event") == "tool_result" and isinstance(text, str):
            yield text


def partition(
    items: list[CorpusItem], app: str, page_names: set[str]
) -> tuple[dict[str, list[Screen]], list[Screen]]:
    """Group labeled screens by declared page and return the remaining labeled screens
    as negative examples. Unlabeled screens are ignored.
    """
    prefix = f"{app}."
    by_page: dict[str, list[Screen]] = {}
    negatives: list[Screen] = []
    for it in items:
        if it.label == UNLABELED:
            continue
        page = it.label[len(prefix) :] if it.label.startswith(prefix) else None
        screen = Screen.read(it.listing)
        if page in page_names:
            by_page.setdefault(page, []).append(screen)
        else:
            negatives.append(screen)
    return by_page, negatives


def write_corpus(path: Path, items: list[CorpusItem]) -> None:
    lines = [
        json.dumps({"label": it.label, "listing": it.listing}, ensure_ascii=False)
        for it in items
    ]
    write_text(path, "\n".join(lines) + "\n")


def read_corpus(path: Path) -> list[CorpusItem]:
    out: list[CorpusItem] = []
    # JSON strings may contain Unicode line separators; only LF ends a record.
    for n, line in enumerate(read_text(path).split("\n"), 1):
        if not line.strip():
            continue
        try:
            rec = load_json(line)
            if (
                not isinstance(rec, dict)
                or not isinstance(rec.get("label"), str)
                or not isinstance(rec.get("listing"), str)
            ):
                raise ValueError("expected an object with string label and listing")
            out.append(CorpusItem(label=rec["label"], listing=rec["listing"]))
        except ValueError as e:
            raise ValueError(f"{path}:{n}: bad corpus line ({e})") from e
    return out
