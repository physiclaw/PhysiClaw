"""Define callbacks for rehearsal progress, tool results, and recorded model exchanges."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.conductor.drive.exchange import Exchange
from physiclaw.contract.dto import ToolCall
from physiclaw.macros.steps import McpCaller

__all__ = ["Emit", "Observe", "OnExchange", "Transform", "McpCaller"]


class Emit(Protocol):
    """Receive one line of rehearsal progress."""

    def __call__(self, line: str, /) -> None: ...


class Observe(Protocol):
    """Receive the original result blocks before any scripted replacement."""

    def __call__(
        self, call: ToolCall, blocks: Sequence[Mapping[str, object]], /
    ) -> None: ...


class Transform(Protocol):
    """Return replacement result blocks, or None to keep the real result."""

    def __call__(
        self, call: ToolCall, blocks: Sequence[Mapping[str, object]], /
    ) -> list[McpBlock] | None: ...


class OnExchange(Protocol):
    """Receive one model request and reply formatted by `exchange.exchanges`."""

    def __call__(self, record: Exchange, /) -> None: ...
