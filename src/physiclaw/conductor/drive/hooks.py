"""Define callbacks for rehearsal progress, tool results, and recorded model exchanges."""

from typing import Protocol

from physiclaw.contract.dto import ToolCall
from physiclaw.macros.steps import McpCaller

__all__ = ["Emit", "Observe", "OnExchange", "Transform", "McpCaller"]


class Emit(Protocol):
    """Receive one line of rehearsal progress."""

    def __call__(self, line: str, /) -> None: ...


class Observe(Protocol):
    """Receive the original result blocks before any scripted replacement."""

    def __call__(self, call: ToolCall, blocks: list[dict], /) -> None: ...


class Transform(Protocol):
    """Return replacement result blocks, or None to keep the real result."""

    def __call__(self, call: ToolCall, blocks: list[dict], /) -> list[dict] | None: ...


class OnExchange(Protocol):
    """Receive one model request and reply formatted by `exchange.exchanges`."""

    def __call__(self, record: dict, /) -> None: ...
