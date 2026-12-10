"""Build session prompts and action catalogs for the engine and CLI preview.

Assembly uses supplied MCP schemas and local files. Provider-specific request
formatting happens later.
"""

import datetime as dt
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass

from physiclaw.agent import layout
from physiclaw.agent.engine import (
    builtin_tool,
    compact,
    jobs,
    memory,
    pitfalls,
    plan,
    prompt,
    scratchpad,
    skill,
)
from physiclaw.agent.engine.builtin_tool import LocalTool
from physiclaw.agent.engine.output import ActionCatalog
from physiclaw.agent.engine.session import Session
from physiclaw.agent.runtime.hook import Trigger
from physiclaw.common import gesture_vocab
from physiclaw.common.config import CONFIG
from physiclaw.contract.dto import Message, SystemMessage, ToolSchema, UserMessage
from physiclaw.macros import store as macro_store
from physiclaw.macros.model import Macro


@dataclass(slots=True)
class PromptBundle:
    """Session prompt, action catalog, and handlers available to the dispatcher.

    The registry includes private local tools. Only eligible actions appear in the
    catalog shown to the model.
    """

    system_prompt: str
    local_registry: dict[str, LocalTool]
    local_schemas: list[ToolSchema]
    layout_incomplete: bool
    builtin_skill_count: int
    user_skill_count: int
    catalog: ActionCatalog
    pitfall_count: int = 0
    macro_count: int = 0


def build_prompt_bundle(
    provider_id: str,
    pack_macros: dict[str, Macro] | None = None,
    *,
    mcp_schemas: Sequence[ToolSchema],
) -> PromptBundle:
    """Build the session prompt and handlers from local state and supplied MCP
    schemas.

    Private playbook macros can be dispatched by their owning plugin. Their names
    and descriptions stay out of the model's prompt and action catalog.
    """
    layout_incomplete = not layout.is_learned()
    builtin_skills = layout.prune_builtin_skills(skill.discover_builtin_skills())
    builtin_skills = layout.fill_builtin_boxes(builtin_skills)
    user_skills = skill.discover_user_skills()
    macros = macro_store.discover_enabled()
    local_registry = builtin_tool.build_registry(user_skills, macros, pack_macros)
    # Private macros require a handler even when there are no macros
    # to advertise to the model.
    local_schemas = [
        schema
        for schema in builtin_tool.schemas(local_registry)
        if macros or schema["name"] != gesture_vocab.RUN_MACRO
    ]
    local_schemas = deepcopy(local_schemas)
    for tool in local_schemas:
        if tool["name"] == gesture_vocab.RUN_MACRO:
            tool["input_schema"]["properties"]["name"]["enum"] = sorted(macros)
        elif tool["name"] == "Skill":
            tool["input_schema"]["properties"]["name"]["enum"] = sorted(user_skills)
    visible_local = {tool["name"] for tool in local_schemas}
    # A hidden local handler still shadows an MCP name at dispatch. Do not
    # advertise a remote schema that would actually invoke that handler.
    visible_mcp = [
        tool
        for tool in mcp_schemas
        if tool["name"] not in local_registry or tool["name"] in visible_local
    ]
    catalog = ActionCatalog.compile(
        visible_mcp, local_schemas, max_scratchpad=scratchpad.MAX_CHARS
    )
    pitfall_items = pitfalls.read() if CONFIG.pitfalls.enabled else []
    system_prompt = prompt.render_system_prompts(
        memory_ctx=memory.load_persistent(),
        builtin_skills_ctx=skill.render_builtin(builtin_skills),
        user_skills_ctx=skill.render_section(user_skills),
        macros_ctx=macro_store.render_section(macros),
        pitfalls_ctx=pitfalls.render_section(pitfall_items),
        provider_id=provider_id,
        action_catalog=catalog.tools,
    )
    return PromptBundle(
        system_prompt=system_prompt,
        catalog=catalog,
        local_registry=local_registry,
        local_schemas=local_schemas,
        layout_incomplete=layout_incomplete,
        builtin_skill_count=len(builtin_skills),
        user_skill_count=len(user_skills),
        pitfall_count=len(pitfall_items),
        macro_count=len(macros),
    )


def build_initial_messages(
    triggers: list[Trigger], system_prompt: str
) -> list[Message]:
    """Return the initial conversation with slots for summaries, memory, and skills."""
    # Keep dates and fired jobs out of the reusable system prompt.
    wake = format_triggers(triggers, cron_ctx=jobs.format_fired(triggers))
    return [
        SystemMessage(content=system_prompt),
        UserMessage(content=wake),
        compact.new_summary_placeholder(),
        compact.new_memory_placeholder(),
        compact.new_skills_placeholder(),
    ]


def apply_request_tails(
    messages: list[Message],
    session: Session,
    *,
    layout_incomplete: bool,
    compaction_keep: int | None = None,
) -> list[Message]:
    """Return the request history with the current scratchpad and plan attached.

    Include a checkpoint when compaction_keep is set and a layout reminder while
    setup is incomplete. The stored messages remain unchanged.
    """
    out = compact.omit_repeated_scratchpads(messages)
    out = scratchpad.inject_tail(out, session.scratchpad)
    out = plan.inject_tail(out, session.plan)
    if compaction_keep is not None:
        out = compact.inject_checkpoint_tail(out, keep=compaction_keep)
    if layout_incomplete:
        out = layout.inject_tail(out)
    return out


def format_triggers(triggers: Iterable[Trigger], *, cron_ctx: str = "") -> str:
    """Return a dated wake message with the triggers and details of any jobs that fired."""
    stamp = dt.datetime.now().strftime("%Y-%m-%d %a %H:%M")
    lines = [
        f"Now: {stamp}",
        "",
        "[Current wake — act on this]",
    ]
    for t in triggers:
        source = t.source or "manual"
        lines.append(f"[{stamp}] {source}: {t.description}")
    if cron_ctx:
        lines.extend(("", cron_ctx))
    return "\n".join(lines)
