"""Validate which sections of persistent memory or recent daily log entries an agent
step may request.

An absent memory declaration grants no memory. The step executor loads the
requested sections.
"""

from physiclaw.conductor.spec.limits import MAX_MEMORY_LOG
from physiclaw.conductor.spec.specfile import INPUT_NAME_RE

ALL = "all"  # the whole memory.md
LOG = "log"  # the recent daily-log window, `log: <n>`
# The parts the ENGINE names; any other key is a slug — one `## <slug>`
# section of memory.md. `memory_gap` branches on this tuple and
# `lints` reads its exemption off it (a part is the engine's own word, so a
# prompt has no reason to spell it), which is why a new part is one row.
PARTS = (ALL, LOG)


def memory_gap(spec: object) -> str | None:
    """Return the first error in a memory declaration, or None when all requested
    parts are valid.
    """
    if not isinstance(spec, dict):
        return "must be a mapping of `<part>: <how much>`"
    for part, value in spec.items():
        if not isinstance(part, str):
            return f"part {part!r} must be a name"
        if part == LOG:
            if isinstance(value, bool) or not isinstance(value, int):
                return f"`{LOG}: {value!r}` must be how many entries, a number"
            if not 1 <= value <= MAX_MEMORY_LOG:
                return f"`{LOG}: {value}` must be from 1 to {MAX_MEMORY_LOG}"
        elif value is not True:
            return (
                f"`{part}: {value!r}` must be `true` — a part is named to "
                "include it, and left out to leave it behind"
            )
        elif part not in PARTS and not INPUT_NAME_RE.fullmatch(part):
            return f"part {part!r} must be a `## <slug>` heading of memory.md"
    return None
