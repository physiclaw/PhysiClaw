"""Substitute configured values for known placeholders in the agent's instruction
documents.
"""

import logging
import re

from physiclaw.common.config import CONFIG

log = logging.getLogger(__name__)

# Engine-enforced thresholds quoted by the doctrine files.
DOCTRINE_TOKENS = {
    "{{same_target_warn}}": str(CONFIG.engine.same_target_warn),
    "{{same_target_block}}": str(CONFIG.engine.same_target_block),
    "{{step_stuck_warn}}": str(CONFIG.engine.step_stuck_warn),
    "{{step_stuck_urgent}}": str(CONFIG.engine.step_stuck_urgent),
    "{{plan_required_after}}": str(CONFIG.engine.plan_required_after),
}


def fill_tokens(name: str, body: str) -> str:
    """Substitute `{{token}}` placeholders; warn on leftovers (a typo'd
    token would otherwise reach the model as literal braces). `name` is
    the source label for the warning (e.g. the doctrine filename).

    NOTE: skill `{{box}}` placeholders are a different token system
    (learned screen elements, resolved by `agent.layout`) — never pass skill bodies through this.
    """
    for token, value in DOCTRINE_TOKENS.items():
        body = body.replace(token, value)
    leftover = re.search(r"\{\{[^}\n]*\}\}|\{\{", body)
    if leftover:
        log.warning(
            "doctrine %s: unresolved placeholder %r",
            name,
            leftover.group(),
        )
    return body
