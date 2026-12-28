"""Shared phone instructions and configuration tokens for MCP and agent prompts."""

import logging
import re
from pathlib import Path

from physiclaw.common.config import CONFIG
from physiclaw.common.text import read_text

log = logging.getLogger(__name__)

CONTEXT_DIR = Path(__file__).resolve().parents[1] / "agent" / "context"

# Engine-enforced thresholds quoted by the doctrine files.
DOCTRINE_TOKENS = {
    "{{same_target_warn}}": str(CONFIG.engine.same_target_warn),
    "{{same_target_block}}": str(CONFIG.engine.same_target_block),
    "{{step_stuck_warn}}": str(CONFIG.engine.step_stuck_warn),
    "{{step_stuck_urgent}}": str(CONFIG.engine.step_stuck_urgent),
    "{{plan_required_after}}": str(CONFIG.engine.plan_required_after),
}


def read_instructions(path: Path) -> str:
    """Render a bundled instruction file without importing the agent."""
    return fill_tokens(path.name, read_text(path))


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
