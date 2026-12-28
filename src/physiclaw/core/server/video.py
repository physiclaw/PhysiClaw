"""Share one camera capture across MJPEG viewers on the same rig."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from sse_starlette.sse import AppStatus
from starlette.responses import StreamingResponse
from starlette.types import Message, Send

from physiclaw.core.orchestration.perception import Preview


@dataclass(frozen=True)
class StreamInfo:
    """Live screen endpoint on the MCP listener."""

    url: str
    media_type: str
    max_fps: int


_BOUNDARY = "physiclaw"
MJPEG_END = f"--{_BOUNDARY}--\r\n".encode("ascii")
STREAM = StreamInfo(
    url="/api/control/stream",
    media_type=f"multipart/x-mixed-replace; boundary={_BOUNDARY}",
    max_fps=15,
)
_FRAME_INTERVAL = 1 / STREAM.max_fps
_SEND_TIMEOUT = 5.0


class VideoStream:
    """Limit the capture rate and let slow viewers skip to the latest frame."""

    def __init__(self, capture: Callable[[float | None], Preview]) -> None:
        self._capture = capture
        self._pending: asyncio.Task[Preview] | None = None
        self._latest: Preview | None = None
        self._next_capture = 0.0

    async def latest(self) -> Preview:
        """Join any capture in progress, even if it spans several frame intervals."""
        if self._pending is None:
            now = time.monotonic()
            if self._latest is not None and now < self._next_capture:
                return self._latest
            previous_at = self._latest.published_at if self._latest else None
            self._next_capture = now + _FRAME_INTERVAL
            self._pending = asyncio.create_task(
                asyncio.to_thread(self._capture, previous_at)
            )
            self._pending.add_done_callback(self._finish_capture)
        # Disconnecting one viewer must leave the shared capture running.
        return await asyncio.shield(self._pending)

    def _finish_capture(self, task: asyncio.Task[Preview]) -> None:
        self._pending = None
        if task.cancelled() or task.exception() is not None:
            self._next_capture = 0.0
            return
        self._latest = task.result()

    async def frames(self, first: Preview) -> AsyncIterator[Preview]:
        """Yield each new frame at most once per viewer."""
        sample = first
        last = None
        while not AppStatus.should_exit:
            if sample.published_at != last:
                last = sample.published_at
                yield sample
            # Skip the wait if another viewer already requested the next frame.
            if self._latest is sample and self._pending is None:
                await asyncio.sleep(max(0, self._next_capture - time.monotonic()))
            if AppStatus.should_exit:
                break
            sample = await self.latest()


def jpeg_part(jpeg: bytes, headers: dict[str, str]) -> bytes:
    """Encode one JPEG and its frame headers as a single MJPEG part."""
    fields = "".join(f"{name}: {value}\r\n" for name, value in headers.items())
    header = (
        f"--{_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
        f"Content-Length: {len(jpeg)}\r\n{fields}\r\n"
    ).encode("ascii")
    return b"".join((header, jpeg, b"\r\n"))


class VideoResponse(StreamingResponse):
    """Bound stalled writes so an abandoned reader cannot hold up shutdown."""

    async def stream_response(self, send: Send) -> None:
        async def write(message: Message) -> None:
            async with asyncio.timeout(_SEND_TIMEOUT):
                await send(message)

        await super().stream_response(write)
