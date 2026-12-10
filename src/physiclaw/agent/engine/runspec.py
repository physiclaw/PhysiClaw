"""Define the settings and per-session resources shared by the turn loop and dispatcher."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from physiclaw.agent.engine.builtin_tool import LocalTool
from physiclaw.agent.engine.policy import Policies
from physiclaw.agent.engine.provenance import PluginBinding
from physiclaw.common.config import CONFIG
from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.contract.dto import ToolCall, ToolSchema
from physiclaw.contract.plugin import EventSink

# Debug interceptors see the executed call, its producer ID, and the real
# result blocks. Returning None preserves the result.
type DebugIntercept = Callable[
    [ToolCall, str | None, list[McpBlock]], list[McpBlock] | None
]


@dataclass(frozen=True, slots=True)
class Settings:
    """Limits and retry settings captured when a run starts.

    Session attempts can retry a STUCK outcome. Provider retries apply to one
    failed request. A zero wall-clock limit disables the session deadline.
    """

    max_turns: int
    max_session_attempts: int
    provider_retry_attempts: int
    retry_backoff_seconds: float
    wait_default_minutes: int
    max_session_seconds: int

    @classmethod
    def from_config(cls) -> "Settings":
        e = CONFIG.engine
        return cls(
            max_turns=e.max_turns,
            max_session_attempts=e.max_attempts,
            provider_retry_attempts=e.provider_retry_attempts,
            retry_backoff_seconds=e.retry_backoff_seconds,
            wait_default_minutes=e.wait_default_minutes,
            max_session_seconds=e.max_session_seconds,
        )


class ToolCaller(Protocol):
    async def call_tool(
        self, name: str, args: dict[str, object], /, *, expires_at: float | None
    ) -> list[McpBlock]: ...


class ModelLog(Protocol):
    def write_native_request(
        self,
        turn: int,
        body: Mapping[str, object],
        /,
        *,
        attempt: int,
        schema_id: str,
        transport: str,
    ) -> None: ...

    def write_response(
        self, turn: int, raw: dict[str, object], /, *, elapsed_ms: int
    ) -> None: ...


@dataclass(slots=True)
class EngineRun:
    """Runtime wiring shared by the generic producer loop and dispatcher."""

    plugins: tuple[PluginBinding, ...]
    mcp: ToolCaller
    schema_by_name: Mapping[str, ToolSchema]
    local_registry: dict[str, LocalTool]
    tr: EventSink
    rlog: ModelLog
    settings: Settings
    policies: Policies
    # Wall-clock cutoff (time.monotonic() value) for this session, or None
    # when `settings.max_session_seconds` is 0 — see `loop.drive`.
    deadline: float | None = None
    # The e2e debug harness's result transformer (debug mode —
    # `physiclaw debug`, env-only; loaded by dotted path like the turn
    # plugins). The producer ID comes from the host-selected binding.
    # None here (production) leaves dispatch untouched.
    debug_intercept: DebugIntercept | None = None
