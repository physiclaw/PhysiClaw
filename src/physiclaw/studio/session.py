"""Serialize Studio's live phone operations over a persistent MCP connection.

One worker owns connection setup, tool calls, and teardown because MCP cancellation
scopes belong to the task that opened them.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol, TypedDict

from physiclaw.agent.engine.mcp_tool import McpClient
from physiclaw.common import verdict
from physiclaw.common.config import server_url
from physiclaw.common.listing import ElementRecord, Screen
from physiclaw.contract.observation import OBSERVATION_META
from physiclaw.macros.steps import McpCaller

log = logging.getLogger(__name__)


type ClientJob[T] = Callable[[McpCaller], Awaitable[T]]
# Jobs in this queue can have different result types. _submit pairs each with its future.
type _Request = tuple[ClientJob[Any], asyncio.Future[Any]]


class ViewReply(TypedDict):
    text: str
    image: dict[str, object] | None
    rows: list[ElementRecord]
    listing: str


class Session(Protocol):
    """Interface for single-tool actions and jobs that use the rig across several calls."""

    @property
    def mcp_url(self) -> str: ...

    @property
    def busy(self) -> bool: ...

    def state(self) -> dict[str, object]: ...

    async def act(self, tool: str, args: dict[str, object]) -> ViewReply: ...

    async def drive[T](self, job: ClientJob[T]) -> T: ...

    async def close(self) -> None: ...


def unpublished(tool: str) -> ValueError:
    """The one refusal for a tool outside the published surface."""
    return ValueError(f"tool {tool!r} is not on the published MCP surface")


def view_reply(blocks: Sequence[Mapping[str, object]]) -> ViewReply:
    """Return the action text, image, element rows, and original listing for Studio.

    Use the image's quality warning as the display text only when there is no
    action text.
    """
    image = next((b for b in blocks if b["type"] == "image"), None)
    listing = verdict.screen_text(blocks)
    text = verdict.action_text(blocks)
    if image is not None and not text:
        meta = image.get("_meta")
        observation = meta.get(OBSERVATION_META) if isinstance(meta, Mapping) else None
        if isinstance(observation, dict) and isinstance(
            warning := observation.get("quality_warning"), str
        ):
            text = warning
    return {
        "text": text,
        "image": (
            {"mime_type": image["mime_type"], "data": image["data"]}
            if image is not None
            else None
        ),
        "rows": [el.to_dict() for el in Screen.read(listing).rows],
        "listing": listing,
    }


class StudioSession:
    """Open an MCP connection on demand and share it across serialized phone operations."""

    def __init__(self, base_url: str | None = None) -> None:
        # Accept the URL with or without the /mcp suffix — McpClient
        # appends it, and users naturally paste the full endpoint.
        self._base = base_url.rstrip("/").removesuffix("/mcp") if base_url else None
        self._client: McpClient | None = None
        self._tools: list[str] = []
        self._lock = asyncio.Lock()
        # MCP's transport opens task-local cancellation scopes. One worker
        # must own connection setup, calls (including reconnect), and teardown.
        self._worker: asyncio.Task[None] | None = None
        self._requests: asyncio.Queue[_Request] | None = None

    @property
    def base_url(self) -> str:
        """The server's control-plane base — what readiness is probed at."""
        return (self._base or server_url()).rstrip("/")

    @property
    def mcp_url(self) -> str:
        return self.base_url + "/mcp"

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def state(self) -> dict[str, object]:
        """Return the connection status and last discovered tools without contacting
        the server.
        """
        return {
            "connected": self._client is not None,
            "mcp_url": self.mcp_url,
            "tools": list(self._tools),
        }

    async def act(self, tool: str, args: dict[str, object]) -> ViewReply:
        """Call one published tool under the rig lock and return its Studio view.

        Unknown tools raise ValueError. Tool-reported failures propagate as
        RuntimeError. A connection failure drops the client so a later call can
        reconnect.
        """

        async def call(client: McpCaller) -> Sequence[Mapping[str, object]]:
            if tool not in self._tools:
                raise unpublished(tool)
            try:
                return await client.call_tool(tool, args)
            except RuntimeError:
                raise
            except Exception as e:
                raise ConnectionError(f"MCP call {tool!r} failed: {e}") from e

        return view_reply(await self.drive(call))

    async def drive[T](self, job: ClientJob[T]) -> T:
        """Run the supplied job with the connected client and hold the rig lock until
        it finishes.

        The job's return value or exception passes through. A ConnectionError also
        discards the client before the next job.
        """
        async with self._lock:
            return await self._submit(job)

    async def _submit[T](self, job: ClientJob[T]) -> T:
        # The caller holds the rig lock until work AND cancellation cleanup
        # finish. A fresh queue prevents abandoned requests from being replayed.
        if self._worker is not None and self._worker.cancelling():
            await self._stop_worker(self._worker)
        if self._worker is None or self._worker.done():
            self._requests = asyncio.Queue()
            self._worker = asyncio.create_task(self._serve(self._requests))
        worker = self._worker
        reply: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        assert self._requests is not None
        self._requests.put_nowait((job, reply))
        try:
            # Also watch the worker: close can cancel it before it even starts.
            await asyncio.wait((reply, worker), return_when=asyncio.FIRST_COMPLETED)
            if reply.done():
                return reply.result()
            raise asyncio.CancelledError("MCP session closed")
        except asyncio.CancelledError:
            reply.cancel()
            await self._stop_worker(worker)
            raise

    async def _serve(self, requests: asyncio.Queue[_Request]) -> None:
        owner = asyncio.current_task()
        assert owner is not None
        try:
            while not owner.cancelling():
                job, reply = await requests.get()
                try:
                    client = await self._connected()
                    result = await job(client)
                except Exception as e:
                    if isinstance(e, ConnectionError):
                        await self._disconnect()
                    if not reply.done():
                        reply.set_exception(e)
                else:
                    if not reply.done():
                        reply.set_result(result)
                # A driver may catch cancellation and return. Still retire its
                # connection instead of waiting forever for another request.
                if reply.cancelled():
                    return
        finally:
            await self._disconnect()

    async def _connected(self) -> McpClient:
        if self._client is None:
            client = McpClient(self._base)
            await client.__aenter__()
            try:
                tools = [t["name"] for t in await client.list_tools()]
            except BaseException as e:
                try:
                    await client.__aexit__(None, None, None)
                except BaseException:
                    log.debug("studio MCP discovery teardown", exc_info=True)
                if isinstance(e, Exception):
                    raise ConnectionError(f"MCP tool discovery failed: {e}") from e
                raise
            self._client = client
            self._tools = tools
            log.info("studio connected (%s, %d tools)", self.mcp_url, len(self._tools))
        return self._client

    async def close(self) -> None:
        """Stop the worker and close the MCP connection. The last discovered tool
        names remain available for display.
        """
        if self._worker is not None:
            await self._stop_worker(self._worker)

    async def _stop_worker(self, worker: asyncio.Task[None]) -> None:
        # Cancel once; repeated caller cancellation must not interrupt MCP's
        # teardown. Shield the join, then propagate any caller cancellation.
        if not worker.done() and not worker.cancelling():
            worker.cancel()
        joined = asyncio.gather(worker, return_exceptions=True)
        cancelled = None
        while not joined.done():
            try:
                await asyncio.shield(joined)
            except asyncio.CancelledError as e:
                cancelled = e
        if self._worker is worker:
            self._worker = None
            self._requests = None
        if cancelled is not None:
            raise cancelled

    async def _disconnect(self) -> None:
        """Only the connection's owner may enter or exit its MCP context."""
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.__aexit__(None, None, None)
            except Exception:
                log.debug("studio MCP teardown", exc_info=True)
