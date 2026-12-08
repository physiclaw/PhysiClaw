"""Define pack file headers, playbook IDs, and their pack-relative filenames.

An entry has its own folder and PLAYBOOK.yml. A child playbook shares that
folder and adds its own name to the entry ID, separated by a dot.
"""

from collections.abc import Mapping
from typing import Any

# APP.yml identifies a pack. Only PLAYBOOK.yml entries are offered at
# boot. Sibling playbooks run through `run:` and share the entry's
# macro and prompt folders.
PACK_FILENAME = "APP.yml"
PLAYBOOK_FILENAME = "PLAYBOOK.yml"
PLAYBOOK_SUFFIX = ".yml"
PACK_MACROS_DIRNAME = "macros"
PACK_PROMPTS_DIRNAME = "prompts"
RESERVED_PACK_DIRS = frozenset({PACK_MACROS_DIRNAME, PACK_PROMPTS_DIRNAME})
PROMPT_SUFFIX = ".md"


KIND_MANIFEST = "manifest"
KIND_ENTRY = "entry"
KIND_PLAYBOOK = "playbook"
KIND_MACRO = "macro"
# Misplaced-file errors use the expected location for each kind.
KIND_HOMES = {
    KIND_MANIFEST: f"the pack's {PACK_FILENAME}",
    KIND_ENTRY: f"<name>/{PLAYBOOK_FILENAME}",
    KIND_PLAYBOOK: f"<entry>/<name>{PLAYBOOK_SUFFIX}, beside the entry that runs it",
    KIND_MACRO: f"{PACK_MACROS_DIRNAME}/<name>{PLAYBOOK_SUFFIX}",
}
FILE_KINDS = tuple(KIND_HOMES)


# Bump the schema when a change would reject or reinterpret an existing file.
PACK_SCHEMA = 1


def schema_gap(declared: Any) -> str | None:
    """Return a diagnostic if the declared schema version is missing or unsupported."""
    reads = f"and this physiclaw reads `schema: {PACK_SCHEMA}`"
    if declared is None:
        return f"no `schema:` — a pack file says which grammar it is in, {reads}"
    if not isinstance(declared, int) or isinstance(declared, bool) or declared < 1:
        return f"`schema: {declared}` must be a whole number from 1, {reads}"
    if declared > PACK_SCHEMA:
        return f"`schema: {declared}` needs a newer physiclaw, {reads}"
    if declared < PACK_SCHEMA:
        return f"`schema: {declared}` is an older grammar, {reads}"
    return None


def header_gap(data: Mapping[str, Any], want: str) -> str | None:
    """Return the first pack header error, or None when the header is valid.

    Check the schema first because another version may interpret the kind differently.
    """
    return schema_gap(data.get("schema")) or kind_gap(data.get("kind"), want)


def kind_gap(declared: Any, want: str) -> str | None:
    """Return a diagnostic if the file kind is missing, unknown, or wrong for its location."""
    if declared is None:
        return f"no `kind:` — a file here starts `kind: {want}`"
    if not isinstance(declared, str) or declared not in FILE_KINDS:
        return f"`kind: {declared}` is not one of {', '.join(FILE_KINDS)}"
    if declared != want:
        return (
            f"`kind: {declared}` sits where `kind: {want}` belongs — "
            f"`kind: {declared}` lives in {KIND_HOMES[declared]}"
        )
    return None


def split_playbook(playbook: str) -> tuple[str, str | None]:
    """Return the entry ID and optional child name from a playbook ID."""
    entry, sep, name = playbook.partition(".")
    return entry, name if sep else None


def entry_of(playbook: str) -> str:
    """Return the entry ID that owns the playbook's folder."""
    return split_playbook(playbook)[0]


def run_by(playbook: str) -> str | None:
    """Return the parent entry ID for a child playbook, or None for an entry."""
    entry, name = split_playbook(playbook)
    return entry if name is not None else None


def own_name(playbook: str) -> str:
    """Return the name the playbook must declare in its own file."""
    entry, name = split_playbook(playbook)
    return name if name is not None else entry


def kind_of(playbook: str) -> str:
    """Return the file kind expected for this playbook ID."""
    return KIND_PLAYBOOK if run_by(playbook) else KIND_ENTRY


def playbook_file(playbook: str) -> str:
    """Return the playbook filename relative to its pack root."""
    entry, name = split_playbook(playbook)
    leaf = PLAYBOOK_FILENAME if name is None else f"{name}{PLAYBOOK_SUFFIX}"
    return f"{entry}/{leaf}"
