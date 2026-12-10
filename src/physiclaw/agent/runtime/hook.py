"""Register and poll the event sources that can wake the agent.

Hooks run in registration order and may be synchronous or asynchronous. A failed
hook is logged so the remaining hooks can still supply triggers.
"""

import importlib
import inspect
import logging
import pkgutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from physiclaw.agent.runtime.stopping import checkpoint

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trigger:
    """A hook firing — what happened, and who reported it.

    `description` is the human-readable reason the hook fired, used to
    build the engine wake prompt. `source` is a short tag
    identifying the hook (e.g. "phone", "cron:daily-cleanup") so the
    dispatch side can group, filter, or log by origin.
    """

    description: str
    source: str = ""
    label: str = ""  # Optional short task name; never replaces the wake prompt.


Hook = Callable[[], Trigger | None | Awaitable[Trigger | None]]
HOOKS_PACKAGE = "physiclaw.agent.hooks"

_hooks: list[Hook] = []
_hooks_loaded = False
# Per hook, retain the last failure and the outage's check count. Key by
# identity because callable objects need not be hashable; _hooks owns them.
_failures: dict[int, tuple[str, int]] = {}


def register[H: Hook](fn: H) -> H:
    """Register a hook. Usable as a decorator or a plain call.

    The function may be sync or async and must take no arguments. It
    must return a `Trigger` when it fires, or `None` when it doesn't.
    If it needs context (an http client, a schedule, bridge state), it
    should read that from module-level state or environment — the
    runtime does not pass any payload.
    """
    _hooks.append(fn)
    return fn


async def check_hooks() -> list[Trigger]:
    """Run every registered hook; return triggers from those that fired.

    Sequential, not concurrent: hooks are expected to be cheap checks,
    and sequential execution keeps logs readable and ordering stable.
    Exceptions are logged per hook and treated as no-trigger so one
    flaky hook can't starve the others.
    """
    triggers: list[Trigger] = []
    for fn in list(_hooks):
        checkpoint()
        try:
            result = fn()
            if inspect.isawaitable(result):
                result = await result
            if result is not None:
                if (
                    not isinstance(result, Trigger)
                    or not isinstance(result.description, str)
                    or not isinstance(result.source, str)
                    or not isinstance(result.label, str)
                ):
                    raise TypeError(
                        "hook must return None or a Trigger with string description, source and label"
                    )
                triggers.append(result)
            previous = _failures.pop(id(fn), None)
            if previous is not None:
                name = getattr(fn, "__name__", repr(fn))
                log.info(
                    "Hook %s recovered after %d failed checks",
                    name,
                    previous[1],
                    extra={
                        "event": "hook.recovered",
                        "attempt": previous[1],
                        "console": True,
                    },
                )
        except Exception as error:
            name = getattr(fn, "__name__", repr(fn))
            signature = f"{type(error).__name__}: {error}"
            previous = _failures.get(id(fn))
            count = previous[1] + 1 if previous else 1
            _failures[id(fn)] = (signature, count)
            log.log(
                logging.ERROR
                if previous is None or previous[0] != signature
                else logging.DEBUG,
                "hook failed: %s",
                name,
                exc_info=True,
                extra={
                    "event": "hook.failed",
                    "attempt": count,
                    "console_message": (
                        f"Hook {name} failed — {signature}; retrying automatically"
                    ),
                    "console_traceback": False,
                },
            )
    return triggers


def clear() -> None:
    """Remove all registered hooks. Intended for tests."""
    global _hooks_loaded
    _hooks.clear()
    _failures.clear()
    _hooks_loaded = False


def load_hooks() -> None:
    """Import public hook modules once so their decorators register them.

    Modules whose names start with an underscore are skipped. A module that fails
    to import is logged and discovery continues.
    """
    global _hooks_loaded
    if _hooks_loaded:
        return
    _hooks_loaded = True
    pkg = importlib.import_module(HOOKS_PACKAGE)
    for info in pkgutil.iter_modules(pkg.__path__, prefix=f"{HOOKS_PACKAGE}."):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        try:
            importlib.import_module(info.name)
            log.debug("loaded hook module: %s", info.name)
        except Exception:
            log.exception("failed to load hook module: %s", info.name)
