"""Build the system prompt and compute its hash for comparisons across sessions.

Wake-specific details go in the user message. Unchanged instructions, tools, and
stored context can therefore reuse the same system prefix across wakes.
"""

import hashlib
from collections.abc import Sequence

from physiclaw.agent import layout
from physiclaw.agent.engine import memory
from physiclaw.agent.llm.context_policy import context_policy_for
from physiclaw.common import doctrine
from physiclaw.contract.dto import ToolSchema

# Keep the prompt prefix stable across sessions.
DOCTRINE_FILE_ORDER = (
    "IDENTITY.md",  # who PhysiClaw is — short, one-paragraph card
    "USER.md",  # who PhysiClaw serves — read from memory/USER.md
    "SOUL.md",  # personality / tone / voice
    "AGENT.md",  # operational rules: Loop / Boundaries / Rules / Continuity
    "PHYSICLAW.md",  # also sent to MCP clients at initialization
    "TOOLS.md",  # extra user-authored tool guidance
    "PERSISTENCE.md",  # memory.md vs YYYY-MM-DD.md + read/write tools
    "JOBS.md",  # jobs.md + create_job/get_job/list_jobs/finish_job (immutable, append-only)
    "MACRO.md",  # run_macro semantics — rendered only when enabled macros exist
    "CONVENTION.md",  # engine turn rules — last so it sits next to mechanics
)


def render_system_prompts(
    *,
    memory_ctx: str = "",
    builtin_skills_ctx: str = "",
    user_skills_ctx: str = "",
    macros_ctx: str = "",
    pitfalls_ctx: str = "",
    provider_id: str = "",
    action_catalog: Sequence[ToolSchema] | None = None,
) -> str:
    """Return the session's system prompt from instruction files, available actions,
    skills, learned layout, and memory.

    The provider's context policy controls the inline tool index. Sections without
    content are omitted.
    """
    # Include macro instructions only when the prompt lists macros the model can run.
    doctrine_skip = () if macros_ctx else ("MACRO.md",)
    lines: list[str] = [
        *_render_doctrine(skip=doctrine_skip),
        *_render_tooling(action_catalog or [], provider_id),
        *_render_section(builtin_skills_ctx),
        *_render_screen_layout(),
        *_render_section(user_skills_ctx),
        *_render_section(macros_ctx),
        *_render_section(pitfalls_ctx),
        *_render_memory(memory_ctx),
    ]
    # No trailing newline: sections end with a separator blank, and the
    # CLI dump asserts byte-equality with this exact string.
    return "\n".join(lines).rstrip("\n")


# ---------- section builders ----------


def _render_doctrine(skip: tuple[str, ...] = ()) -> list[str]:
    """Emit one `## <FileName>` block per file in DOCTRINE_FILE_ORDER,
    bodies injected raw under a `# Doctrine` wrapper. Re-read every call
    so file edits take effect on the next wake without a restart. `skip`
    drops slots whose feature is inactive this session (MACRO.md)."""
    files = _load_doctrine_files(skip)
    if not files:
        return []
    out: list[str] = ["# Doctrine", ""]
    for name, body in files:
        out.append(f"## {name}")
        out.append("")
        out.append(body)
        out.append("")
    return out


def _load_doctrine_files(skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """Return nonempty instruction files in prompt order after substituting configured
    tokens.

    USER.md comes from the user's memory directory. Files named in skip are
    omitted.
    """
    out: list[tuple[str, str]] = []
    for name in DOCTRINE_FILE_ORDER:
        if name in skip:
            continue
        if name == "USER.md":
            body = doctrine.fill_tokens(name, memory.load_user())
        else:
            path = doctrine.CONTEXT_DIR / name
            body = doctrine.read_instructions(path).rstrip() if path.exists() else ""
        if body:
            out.append((name, body))
    return out


def _render_tooling(
    action_catalog: Sequence[ToolSchema], provider_id: str = ""
) -> list[str]:
    """Render the same eligible actions used by the TurnOutput schema.

    Context policies with inline_tool_index=False omit this redundant index.
    An empty catalog renders no index, useful for static doctrine previews.
    """
    if not context_policy_for(provider_id).inline_tool_index or not action_catalog:
        return []
    out: list[str] = [
        "## Tooling",
        "",
        "Choose exactly one case-sensitive action key in TurnOutput.action.",
        "",
    ]
    for s in action_catalog:
        name = s.get("name") or ""
        if not name:
            continue
        desc = _first_sentence(s.get("description") or "")
        out.append(f"- **{name}** — {desc}" if desc else f"- **{name}**")
    out.append("")
    return out


def _render_section(ctx: str) -> list[str]:
    """Return the preformatted section and a separator, or no lines for an empty
    section.
    """
    return [ctx, ""] if ctx else []


def _render_screen_layout() -> list[str]:
    """Inject the learned screen layout (Spotlight + chat input boxes +
    keyboard) once ALL three pages are captured. Read from
    ``~/.physiclaw/screen-layout/`` at session start — cache-stable.

    Nothing here until setup is complete: while pages are still missing the
    turn-volatile tail reminder (`layout.inject_tail`) lists the fields
    left to capture, and each `report_screen_layout` result confirms the save
    and how many remain. Once the last box lands, this loads the full layout on
    the next wake.
    """
    if not layout.is_learned():
        return []
    md = layout.load_layout_md() or "not set yet"
    return ["## Screen layout", "", md, ""]


def _render_memory(memory_ctx: str) -> list[str]:
    """Memory snapshot for this session. Sits ABOVE the cache boundary
    because it is byte-stable for the session's lifetime — re-emitted
    identically on every turn within one wake."""
    if not memory_ctx:
        return []
    return ["## memory.md", "", memory_ctx, ""]


def _first_sentence(text: str) -> str:
    """First sentence (or first line) of a tool description. Used to
    keep the inline tooling card to one line per tool."""
    text = text.strip()
    if not text:
        return ""
    line = text.splitlines()[0].strip()
    # Prefer a period-space cutoff, then a semicolon-space cutoff. This
    # intentionally simple heuristic does not recognize abbreviations.
    for sep in (". ", "; "):
        idx = line.find(sep)
        if 0 < idx < 200:
            return line[: idx + 1].rstrip()
    return line[:200].rstrip()


# provider.chat.history.serialize_history places cache markers using each
# adapter's CacheMarkers strategy. Prompt assembly supplies the content;
# the provider owns its wire representation.


def prefix_hash(system_prompt: str) -> str:
    """sha256 of the SYSTEM prompt content. Logged at session start so
    cache-hit rates are verifiable across wakes — the hash stays
    identical while doctrine/memory/tools don't change."""
    if not isinstance(system_prompt, str):
        raise ValueError(
            f"prefix_hash: system_prompt must be str, got {type(system_prompt).__name__}"
        )
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()


# ---------- offline dump ----------


def dump(
    *,
    action_catalog: Sequence[ToolSchema] | None = None,
    memory_ctx: str = "",
    builtin_skills_ctx: str = "",
    user_skills_ctx: str = "",
    macros_ctx: str = "",
    pitfalls_ctx: str = "",
    provider_id: str = "",
) -> str:
    """Render the SYSTEM prompt the same way the engine does, with all
    inputs optional so callers can dump the static skeleton without
    spinning up MCP or loading memory."""
    return render_system_prompts(
        action_catalog=action_catalog,
        memory_ctx=memory_ctx,
        builtin_skills_ctx=builtin_skills_ctx,
        user_skills_ctx=user_skills_ctx,
        macros_ctx=macros_ctx,
        pitfalls_ctx=pitfalls_ctx,
        provider_id=provider_id,
    )
