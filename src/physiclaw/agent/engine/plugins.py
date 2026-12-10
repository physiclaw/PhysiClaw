"""Load the configured turn producers and optional debug result interceptor.

An empty plugin setting selects the defaults. The value none disables optional
producers. Invalid registrations are logged and skipped so other producers can
still run.
"""

import importlib
import logging
import os
from typing import cast

from physiclaw.agent.engine.provenance import PluginBinding
from physiclaw.agent.engine.runspec import DebugIntercept
from physiclaw.common.config import CONFIG, DEBUG_ENV_VAR
from physiclaw.contract.plugin import (
    PluginRegistration,
    TurnPlugin,
)

log = logging.getLogger(__name__)

# What an empty `[agent] plugins` resolves to.
PLAYBOOK_FACTORY = "physiclaw.conductor.plugin:build"
DECISION_FACTORY = "physiclaw.decision.plugin:build"
DEFAULT_PLUGINS = f"{PLAYBOOK_FACTORY},{DECISION_FACTORY}"

DISABLED = "none"


def load_plugins() -> tuple[PluginBinding, ...]:
    """Return successfully loaded plugin bindings in configuration order.

    Each registration needs a unique ID and a distinct plugin instance.
    """
    raw = CONFIG.agent.plugins.strip()
    if raw.lower() == DISABLED:
        log.debug("Turn plugins disabled by config")
        return ()
    out: list[PluginBinding] = []
    loaded: list[str] = []
    ids: set[str] = {"physiclaw.llm"}
    for path in _paths(raw or DEFAULT_PLUGINS):
        try:
            mod_name, _, attr = path.partition(":")
            register = getattr(importlib.import_module(mod_name), attr)
            registration = register()
            if not isinstance(registration, PluginRegistration):
                raise TypeError("factory must return PluginRegistration")
            if registration.id in ids:
                raise ValueError(f"duplicate plugin id {registration.id!r}")
            plugin = registration.create()
            if any(binding.plugin is plugin for binding in out):
                raise ValueError(
                    "each plugin registration must create a distinct instance"
                )
        except Exception:
            log.warning("turn plugin %r failed to load — skipped", path, exc_info=True)
            continue
        if not isinstance(plugin, TurnPlugin):
            log.warning("turn plugin %r does not satisfy TurnPlugin — skipped", path)
            continue
        # Presentation affects logs only; all slots have the same execution checks.
        playbook = path == PLAYBOOK_FACTORY
        out.append(
            PluginBinding(
                id=registration.id,
                plugin=plugin,
                name=registration.name,
                presentation="playbook" if playbook else "plugin",
            )
        )
        ids.add(registration.id)
        loaded.append(f"{registration.name} ({registration.id}, {path})")
    log.debug("Turn plugins: %s", ", ".join(loaded) or "(none loaded)")
    return tuple(out)


def _paths(raw: str) -> list[str]:
    return [p.strip() for p in raw.split(",") if p.strip()]


# Keep the optional debugger out of the engine's import graph.
DEBUG_INTERCEPT = "physiclaw.debug.interceptor:build"


def load_debug_intercept() -> DebugIntercept | None:
    """Return the debug interceptor, or None when disabled or unable to load."""
    if not os.environ.get(DEBUG_ENV_VAR):
        return None
    try:
        mod_name, _, attr = DEBUG_INTERCEPT.partition(":")
        interceptor = getattr(importlib.import_module(mod_name), attr)()
        intercept = interceptor.intercept
        if not callable(intercept):
            raise TypeError("debug interceptor must provide a callable intercept")
    except Exception:
        log.warning(
            "Debug interceptor failed to load — keeping real tool results",
            exc_info=True,
        )
        return None
    log.warning(
        "Channel actions still run on the phone. Playbooks can see the scripted "
        "thread after a successful full replay of channel/open or channel/send, "
        "or when a peek recognizes the thread."
    )
    return cast(DebugIntercept, intercept)
