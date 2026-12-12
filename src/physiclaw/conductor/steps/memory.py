"""Read only the memory sections or daily log entries declared by an agent step.

An unmatched section contributes empty text. Undeclared memory stays out of the
step's model request.
"""

from collections.abc import Mapping

from physiclaw.common import daylog, paths
from physiclaw.common.text import read_text
from physiclaw.conductor.spec.memory import ALL, LOG, PARTS


def load(spec: Mapping[str, object]) -> dict[str, str]:
    """Return the requested memory sections and log entries keyed by their declared
    names.

    Read the persistent memory file only when needed. A section with no matching
    heading yields empty text.
    """
    slugs = [p for p in spec if p not in PARTS]
    text = _memory_text() if slugs or ALL in spec else ""
    sections = split_sections(text) if slugs else []
    out = {slug: match_sections(sections, slug) for slug in slugs}
    if ALL in spec:
        out[ALL] = text
    if LOG in spec:
        count = spec[LOG]
        if type(count) is not int:
            raise ValueError("log entry count must be an integer")
        out[LOG] = daylog.load_recent_entries(count)
    return out


def _memory_text() -> str:
    f = paths.memory_file()
    return read_text(f).strip() if f.exists() else ""


# One parsed section: (heading tokens, whole section text).
Sections = list[tuple[frozenset[str], str]]


def split_sections(text: str) -> Sections:
    """The file carved at its `## ` headings — parsed once, matched many
    times."""
    sections: Sections = []
    tokens: frozenset[str] | None = None
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if tokens is not None:
                sections.append((tokens, "\n".join(body).strip()))
            tokens = frozenset(line[3:].casefold().split())
            body = [line]
        elif tokens is not None:
            body.append(line)
    if tokens is not None:
        sections.append((tokens, "\n".join(body).strip()))
    return sections


def match_sections(sections: Sections, slug: str) -> str:
    wanted = slug.casefold()
    return "\n".join(body for tokens, body in sections if wanted in tokens)
