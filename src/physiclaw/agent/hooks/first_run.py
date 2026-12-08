"""Wake the agent once per process if the screen layout still needs to be learned.

A newly calibrated phone can have a static screen, so the first capture cannot
depend on a screen-change event.
"""

import logging

from physiclaw.agent import layout
from physiclaw.agent.runtime.hook import Trigger, register

log = logging.getLogger(__name__)

_fired = False


@register
def first_run_layout() -> Trigger | None:
    """Return one setup trigger when the layout is incomplete, then stay idle."""
    global _fired
    if _fired or layout.is_learned():
        return None
    _fired = True
    log.info("screen layout not learned — waking agent for first-run setup")
    return Trigger(
        description=(
            "First run: learn the screen layout (input boxes, keyboard, Paste) "
            "before handling any request — follow the `screen-layout` skill "
            "(inlined under `## Built-in Skills` when present in your system "
            "prompt; otherwise load it with the Skill tool)."
        ),
        source="first-run",
    )
