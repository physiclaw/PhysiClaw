"""Review up to three Taobao/Tmall links and up to three AliExpress links.

For each marketplace, choose from the links shown least often in the past
30 days. A new or changed link starts with a count of zero. Record the
displayed links as checked before opening any of them. In a terminal,
press a key to open the next link or q or Esc to quit.
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
import webbrowser
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

from hardware.build_lock import locked_main
from hardware.documents import BuildError
from hardware.documents.bom import PurchasingRow
from hardware.documents.bom.loader import load_purchasing_rows
from hardware.documents.common import LocalizedText, loc
from hardware.documents.dimensions import resolve_dimensions
from hardware.documents.source import read_json, write_json
from hardware.documents.sourcing import VENDOR_FILES, load_sourcing_data
from hardware.documents.sourcing.links import (
    clean_supplier_url,
    extract_urls,
    platform_for,
)
from hardware.documents.sourcing.loader import (
    OPTIONAL_TOOLS_FILE as OPTIONAL_TOOLS_FILE,
)
from hardware.documents.sourcing.loader import load_optional_tools
from hardware.documents.sourcing.rows import (
    has_offer,
    offer_description,
    resolve_columns,
    sync_entries,
)
from hardware.documents.sourcing.types import Accessory, OptionalTool, Supplier
from hardware.log_style import _color_enabled, _encode, _fit_line
from hardware.port import terminal
from hardware.port.locks import file_lock
from hardware.scheme import OUTPUT_DIR

STATE_FILE = OUTPUT_DIR / ".url-checks.json"
PER_PLATFORM = 3
COVERAGE_WINDOW = timedelta(days=30)
PLATFORMS = {
    "taobao": ("Taobao", "T"),
    "aliexpress": ("AliExpress", "A"),
}
# Soft marketplace accents and links; body text keeps the terminal's foreground.
PALETTE = {
    "taobao": "1;38;5;173",  # warm orange
    "aliexpress": "1;38;5;141",  # lavender
    "url": "38;5;74",  # sky blue
    "muted": "38;5;244",  # slate gray
    "strong": "1",
}


@dataclass(frozen=True)
class Usage:
    part_id: str
    component: str
    spec: str
    qty: str
    supplier: str
    product: str
    bom_position: int
    vendor_position: int
    bom_count: int
    source: str = "supplier"

    @property
    def importance(self) -> float:
        bom_weight = (
            0.5
            if self.source == "optional"
            else 2 - (self.bom_position - 1) / max(1, self.bom_count - 1)
        )
        return bom_weight * max(1, 4 - self.vendor_position)


@dataclass
class Candidate:
    url: str
    platform: str
    usages: list[Usage]

    @property
    def importance(self) -> float:
        # Shared URLs inherit their most important use, rather than accumulating
        # an arbitrary bonus for appearing in several rows.
        return max(usage.importance for usage in self.usages)

    @property
    def fingerprint(self) -> str:
        # Moving rows or supplier slots changes priority, not what was checked.
        selections = [
            {
                key: value
                for key, value in asdict(usage).items()
                if key not in {"bom_position", "vendor_position", "bom_count"}
                and (key != "source" or value != "supplier")
            }
            for usage in self.usages
        ]
        payload = json.dumps(
            sorted(selections, key=lambda item: json.dumps(item, sort_keys=True)),
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class _ToolRow(TypedDict):
    part_id: str
    component: LocalizedText
    spec: LocalizedText
    qty: NotRequired[str]


def collect_candidates[Entry](
    rows: Sequence[PurchasingRow],
    vendors: Mapping[str, list[Entry]],
    optional_tools: Sequence[OptionalTool] | None = None,
) -> list[Candidate]:
    by_url: dict[str, Candidate] = {}

    def add_links(
        row: PurchasingRow | _ToolRow,
        index: int,
        lang: str,
        *,
        value: object = None,
        supplier: Supplier | Accessory | None = None,
        position: int = 1,
        source: str = "supplier",
    ) -> None:
        primary_url = None
        name = None
        product = ""
        if supplier is not None:
            name = loc(supplier.get("name") or "", lang)
            product = offer_description(supplier, lang)
            offer_url = supplier.get("url", "")
            fields: list[object] = [
                name,
                supplier.get("product"),
                supplier.get("spec"),
                offer_url,
            ]
            # Only the main supplier cells open ordering dialogs.
            if source == "supplier":
                primary_url = clean_supplier_url(offer_url)
                fields.append(supplier.get("details"))
            value = fields
        for url in extract_urls(value, lang):
            platform = platform_for(url)
            if platform not in PLATFORMS:
                continue
            detail = primary_url is not None and url != primary_url
            usage = Usage(
                part_id=row["part_id"],
                component=loc(row.get("component", ""), lang),
                spec=loc(row.get("spec", ""), lang),
                qty=row.get("qty", ""),
                supplier=name if name is not None else urlsplit(url).hostname or "",
                product=product,
                bom_position=index + 1,
                vendor_position=position,
                bom_count=len(rows),
                source="details" if detail else source,
            )
            candidate = by_url.setdefault(url, Candidate(url, platform, []))
            if usage not in candidate.usages:
                candidate.usages.append(usage)

    for lang, authored in vendors.items():
        entries, added, stale = sync_entries(
            rows, authored, source=VENDOR_FILES[lang].name
        )
        if added or stale:
            raise BuildError(
                f"Supplier rows for {lang} are out of sync; run make hw-check"
            )
        entries = resolve_dimensions(entries, source=str(VENDOR_FILES[lang]))
        columns = resolve_columns(entries, lang)
        for vendor_index, column in enumerate(columns.suppliers):
            for bom_index, (row, supplier) in enumerate(
                zip(rows, column.values, strict=True)
            ):
                if supplier is None or not has_offer(supplier, lang):
                    continue
                add_links(
                    row,
                    bom_index,
                    lang,
                    supplier=supplier,
                    position=vendor_index + 1,
                )

        # Associate each shared link with every part it covers.
        for key, values in (
            ("inquiry", columns.inquiries),
            ("note", columns.notes.values),
            ("ref", columns.refs.values),
        ):
            for index, (row, value) in enumerate(zip(rows, values, strict=True)):
                if key == "inquiry" and "{inquiry}" not in columns.notes.values[index]:
                    continue
                add_links(row, index, lang, value=value, source=key)
        for index, row in enumerate(rows):
            for position, accessory in enumerate(columns.accessories[index], 1):
                add_links(
                    row,
                    index,
                    lang,
                    supplier=accessory,
                    position=position,
                    source="accessory",
                )
            add_links(row, index, lang, value=row, source="bom")

        for index, tool in enumerate(optional_tools or []):
            tool_row: _ToolRow = {
                "part_id": loc(tool["name"], lang),
                "component": tool["name"],
                "spec": tool.get("spec", ""),
            }
            for position, supplier in enumerate(
                tool.get("sources", {}).get(lang, []), 1
            ):
                if not has_offer(supplier, lang):
                    continue
                add_links(
                    tool_row,
                    index,
                    lang,
                    supplier=supplier,
                    position=position,
                    source="optional",
                )
            metadata = [tool["name"], tool.get("spec", ""), tool["purpose"]]
            add_links(tool_row, index, lang, value=metadata, source="optional")
    return list(by_url.values())


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("check times must include a timezone")
    return parsed


class URLCheck(TypedDict):
    fingerprint: str
    checked_at: str
    last_round: int
    shown_at: list[str]


class ReviewHistory(TypedDict):
    version: int
    round_index: int
    checks: dict[str, URLCheck]


def load_state(path: Path) -> ReviewHistory:
    try:
        state = read_json(path)
        if not isinstance(state, dict):
            raise ValueError("expected a history object")
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("unsupported version")
        round_index = state["round_index"]
        if type(round_index) is not int or round_index < 0:
            raise ValueError("invalid recommendation round")
        checks = state["checks"]
        if not isinstance(checks, dict):
            raise ValueError("expected a URL-to-check mapping")
        for check in checks.values():
            if not isinstance(check, dict) or not isinstance(check["fingerprint"], str):
                raise ValueError("invalid check record")
            parse_time(check["checked_at"])
            if not isinstance(check["shown_at"], list):
                raise ValueError("invalid shown_at history")
            for timestamp in check["shown_at"]:
                parse_time(timestamp)
            last_round = check["last_round"]
            if type(last_round) is not int or not 0 <= last_round <= round_index:
                raise ValueError("invalid URL recommendation round")
        return {"version": 1, "round_index": round_index, "checks": checks}
    except FileNotFoundError:
        return {"version": 1, "round_index": 0, "checks": {}}
    except (BuildError, OSError, ValueError, KeyError, TypeError) as exc:
        raise BuildError(f"Cannot read URL review history {path}: {exc}") from exc


def save_state(path: Path, state: ReviewHistory) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, state)


@contextmanager
def history_lock(path: Path) -> Iterator[Path]:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the sidecar: replacing the JSON must not replace the locked inode.
    with ExitStack() as resources:
        try:
            resources.enter_context(file_lock(path.with_name(path.name + ".lock")))
        except BlockingIOError:
            raise BuildError(f"URL history already in use: {path}") from None
        yield path


def last_checked(candidate: Candidate, state: ReviewHistory) -> datetime | None:
    check = state["checks"].get(candidate.url)
    if check is None or check["fingerprint"] != candidate.fingerprint:
        return None
    return parse_time(check["checked_at"])


def recent_recommendations(
    check: URLCheck, cutoff: datetime, *, until: datetime | None = None
) -> list[str]:
    timestamps = []
    for timestamp in check["shown_at"]:
        when = parse_time(timestamp)
        if when > cutoff and (until is None or when <= until):
            timestamps.append(timestamp)
    return timestamps


def select_round(
    candidates: Sequence[Candidate],
    state: ReviewHistory,
    now: datetime,
    *,
    rng: random.Random | None = None,
) -> dict[str, Candidate]:
    rng = rng or random.SystemRandom()
    cutoff = now - COVERAGE_WINDOW
    checked_times = {
        candidate.url: last_checked(candidate, state) for candidate in candidates
    }
    counts = {
        candidate.url: len(
            recent_recommendations(state["checks"][candidate.url], cutoff, until=now)
        )
        if checked_times[candidate.url] is not None
        else 0
        for candidate in candidates
    }
    # Cache draws per URL: sort comparisons and coverage selection must use the
    # same priority. Outside roughly a 5% score gap, ordering cannot reverse.
    draws = {
        candidate.url: (rng.uniform(0.975, 1.025), rng.random())
        for candidate in sorted(candidates, key=lambda item: item.url)
    }

    def priority(candidate: Candidate) -> tuple[bool, float, int, float, int, int, str]:
        checked = checked_times[candidate.url]
        elapsed_days = max(0, (now - checked).total_seconds()) / 86400 if checked else 1
        score = candidate.importance * elapsed_days
        first = min(
            (usage.bom_position, usage.vendor_position) for usage in candidate.usages
        )
        return (
            checked is not None,
            -score * draws[candidate.url][0],
            state["checks"][candidate.url]["last_round"] if checked else 0,
            draws[candidate.url][1],
            first[0],
            first[1],
            candidate.url,
        )

    selected = {}
    for platform, (_, prefix) in PLATFORMS.items():
        pool = [candidate for candidate in candidates if candidate.platform == platform]
        if not pool:
            continue
        # Finish count 0 before count 1, then count 1 before count 2, and so on.
        # A final batch can be smaller than three; pools advance independently.
        minimum = min(counts[candidate.url] for candidate in pool)
        ranked = sorted(
            (candidate for candidate in pool if counts[candidate.url] == minimum),
            key=priority,
        )
        chosen = ranked[:PER_PLATFORM]
        for index, candidate in enumerate(chosen, 1):
            selected[f"{prefix}{index}"] = candidate
    return selected


def record_round(
    selected: Mapping[str, Candidate], state: ReviewHistory, now: datetime
) -> ReviewHistory:
    round_index = state["round_index"] + 1
    timestamp = now.isoformat()
    checks = dict(state["checks"])
    for candidate in selected.values():
        fingerprint = candidate.fingerprint
        previous = checks.get(candidate.url)
        timestamps = (
            recent_recommendations(previous, now - COVERAGE_WINDOW)
            if previous and previous["fingerprint"] == fingerprint
            else []
        )
        checks[candidate.url] = {
            "fingerprint": fingerprint,
            "checked_at": timestamp,
            "last_round": round_index,
            "shown_at": [*timestamps, timestamp],
        }
    return {
        "version": 1,
        "round_index": round_index,
        "checks": checks,
    }


def print_round(
    selected: Mapping[str, Candidate],
    state: ReviewHistory,
    now: datetime,
    state_path: Path,
    *,
    verbose: bool = False,
) -> None:
    color = _color_enabled()
    columns = max(1, shutil.get_terminal_size(fallback=(100, 24)).columns - 1)

    def styled(text: str, tone: str | None = None) -> str:
        text = _encode(text, sys.stdout)
        return f"\033[{PALETTE[tone]}m{text}\033[0m" if color and tone else text

    printed_group = False
    for platform, (label, _) in PLATFORMS.items():
        group = [item for item in selected.values() if item.platform == platform]
        if not group:
            continue
        if printed_group:
            print()
        printed_group = True
        print(styled(label, platform) + styled(f" ({len(group)})", "muted"))
        for candidate in group:
            checked = last_checked(candidate, state)
            age = ""
            if checked:
                age = f"{max(0, (now - checked).total_seconds()) / 86400:.1f}d ago"
            elif candidate.url in state["checks"]:
                age = "changed"
            usages = sorted(candidate.usages, key=lambda item: item.bom_position)
            part_ids = list(dict.fromkeys(usage.part_id for usage in usages))
            parts = ", ".join(part_ids)
            if not verbose and len(parts) > 48 and len(part_ids) > 1:
                families = {part_id.split("-", 1)[0] for part_id in part_ids}
                parts = (
                    f"{next(iter(families))} ({len(part_ids)} parts)"
                    if len(families) == 1
                    else f"{part_ids[0]} (+{len(part_ids) - 1})"
                )
            suppliers = ", ".join(dict.fromkeys(usage.supplier for usage in usages))
            primary = max(usages, key=lambda usage: usage.importance)
            if primary.source == "optional":
                rank = f"Tool / Vendor {primary.vendor_position}"
            elif primary.source in {"supplier", "details"}:
                rank = f"Bom {primary.bom_position} / Vendor {primary.vendor_position}"
            else:
                rank = f"Bom {primary.bom_position} / {primary.source}"
            option_text = "; ".join(
                dict.fromkeys(usage.product for usage in usages if usage.product)
            )
            spans = [
                (parts, "strong"),
                (" | ", "muted"),
                (suppliers, None),
                (
                    f" | {rank}" + (f" | {age}" if age else ""),
                    "muted",
                ),
            ]
            if option_text and not verbose:
                spans.extend([(" | ", "muted"), (option_text, None)])
            # Escapes take display space too; fit what the stream can render.
            spans = [(_encode(text, sys.stdout), tone) for text, tone in spans]
            summary = "".join(text for text, _ in spans)
            if not verbose:
                summary = _fit_line(summary, columns)
            # Fit visible text before adding ANSI codes; shared fitting handles
            # wide Chinese characters without truncating the URL below it.
            rendered = []
            for text, tone in spans:
                fragment, summary = summary[: len(text)], summary[len(text) :]
                if fragment:
                    rendered.append(styled(fragment, tone))
            print("".join(rendered))
            print(styled(candidate.url, "url"))
            if verbose:
                for usage in usages:
                    print(
                        styled(
                            f"  BOM #{usage.bom_position}, vendor {usage.vendor_position}: "
                            f"{usage.part_id} — {usage.supplier}"
                        )
                    )
                    print(
                        styled(
                            f"    Need: {usage.component}; {usage.spec}; qty {usage.qty}"
                        )
                    )
                    if usage.product:
                        print(styled(f"    {usage.product}"))
    if verbose:
        print(styled(f"History: {state_path}", "muted"))


def open_round(selected: Mapping[str, Candidate]) -> None:
    """Open one listed URL per keypress when running in a terminal."""
    if not selected or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return

    def redraw(message: str) -> None:
        columns = max(1, shutil.get_terminal_size(fallback=(100, 24)).columns - 1)
        message = _encode(message, sys.stdout)
        print("\r" + _fit_line(message, columns).ljust(columns), end="", flush=True)

    print()
    try:
        with terminal.key_input():
            for index, candidate in enumerate(selected.values(), 1):
                label = PLATFORMS[candidate.platform][0]
                prompt = (
                    f"Open {index}/{len(selected)} · {label} · any key (q/Esc quits): "
                )
                redraw(prompt)
                if terminal.read_key() in {"", "q", "Q", "\x1b", "\x04"}:
                    break
                opened = webbrowser.open(candidate.url, new=2, autoraise=False)
                redraw(prompt + ("opened" if opened else "failed; use the URL above"))
    finally:
        print()


@locked_main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state", type=Path, default=STATE_FILE, help="review history JSON path"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show full BOM specifications and history path",
    )
    args = parser.parse_args(argv)
    try:
        candidates = collect_candidates(
            load_purchasing_rows(),
            {
                lang: load_sourcing_data(path, missing_ok=False)
                for lang, path in VENDOR_FILES.items()
            },
            load_optional_tools(OPTIONAL_TOOLS_FILE),
        )
        with history_lock(args.state) as state_path:
            state = load_state(state_path)
            now = datetime.now(UTC)
            selected = select_round(candidates, state, now)
            print_round(selected, state, now, state_path, verbose=args.verbose)
            sys.stdout.flush()
            # Record every shown URL before optional browser interaction.
            save_state(state_path, record_round(selected, state, now))
        open_round(selected)
        return 0
    except (BuildError, OSError) as exc:
        print(_encode(f"hw-url: {exc}", sys.stderr), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
