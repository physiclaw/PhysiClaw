"""Append dated activity entries and read recent entries from the agent's daily
Markdown logs.
"""

import datetime as dt
import re
from pathlib import Path

from physiclaw.common import paths
from physiclaw.common.text import append_line, read_text

# Limit the search even when an empty memory directory has no entries.
_LOOKBACK_DAYS_CEILING = 365

# `append_log` writes `[HH:MM] …`. `load_recent_entries` rewrites the
# prefix to `[YYYY-MM-DD HH:MM] …` using the file's date so a merged-day
# view stays unambiguous about cross-day order.
_TIME_PREFIX_RE = re.compile(r"^\[(\d{2}:\d{2})\]\s*(.*)$")


def stamped(entry: str) -> str:
    """Prefix the entry with the current local time in hours and minutes."""
    return f"[{dt.datetime.now():%H:%M}] {entry}"


def append_log(entry: str, root: Path | None = None) -> None:
    """Append one entry to today's local-date log and create the dated header if
    necessary.

    The caller supplies any time prefix. Internal line breaks are folded to spaces
    so one entry cannot create extra records. Blank entries are ignored.
    """
    entry = " ".join(line.strip() for line in entry.splitlines() if line.strip())
    if not entry:
        return
    mem = root if root is not None else paths.memory_dir()
    mem.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    path = mem / f"{today}.md"
    header = f"# {today}\n\n" if not path.exists() else ""
    append_line(path, header + entry)


def load_recent_entries(n: int, root: Path | None = None) -> str:
    """Last N log entries across daily files, most recent first.

    Walks `memory/YYYY-MM-DD.md` from today backward, accumulating
    non-empty content lines. If today's file has fewer than N entries,
    yesterday's is read too, and so on, up to the lookback ceiling.
    The `# YYYY-MM-DD` header line and blank lines are skipped — only
    actual entries count toward N.

    Each line's `[HH:MM]` prefix is rewritten to `[YYYY-MM-DD HH:MM]`
    using the file's date so the merged stream is unambiguous about
    when each entry happened. Lines without a time prefix pass through
    unchanged. Returns "" if no entries are found within the ceiling.
    """
    mem = root if root is not None else paths.memory_dir()
    today = dt.date.today()
    collected: list[str] = []
    for i in range(_LOOKBACK_DAYS_CEILING):
        if len(collected) >= n:
            break
        d = today - dt.timedelta(days=i)
        p = mem / f"{d.isoformat()}.md"
        try:
            text = read_text(p)
        except FileNotFoundError:
            continue
        # Files are append-order (oldest line first). Reverse before
        # taking from a single file so the most recent line in that
        # file appears first in the merged output.
        per_file: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            per_file.append(_stamp_date(stripped, d))
        for line in reversed(per_file):
            collected.append(line)
            if len(collected) >= n:
                break
    if not collected:
        return ""
    return "\n".join(collected)


def _stamp_date(line: str, d: dt.date) -> str:
    m = _TIME_PREFIX_RE.match(line)
    if not m:
        return line
    return f"[{d.isoformat()} {m.group(1)}] {m.group(2)}"
