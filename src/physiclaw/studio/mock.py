"""A recorded session standing in for the phone — `physiclaw studio
--session <id>`.

Each recorded screen view in events.jsonl supplies a frame. Peeking
shows the current frame and a gesture advances to the next one.
"""

import asyncio
import base64
import json
from dataclasses import dataclass
from pathlib import Path

from physiclaw.common import gesture_vocab
from physiclaw.common.listing import is_header, is_screen
from physiclaw.common.logger.session_artifacts import mime_for, resolve_image
from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.common.text import iter_jsonl
from physiclaw.studio.session import ClientJob, ViewReply, unpublished, view_reply

# What the mock publishes: the gesture vocabulary, the camera view, and
# the clipboard. Not `screenshot` — a recording holds no phone capture,
# and the page greys out what a session does not publish.
MOCK_TOOLS = (gesture_vocab.CAMERA_VIEW_TOOLS - {gesture_vocab.SEQUENCE}) | {
    gesture_vocab.SEND_TO_CLIPBOARD
}


@dataclass(frozen=True)
class Frame:
    image: Path
    listing: str | None

    def blocks(self) -> list[McpBlock]:
        data = base64.b64encode(self.image.read_bytes()).decode()
        reply: list[McpBlock] = [
            {"type": "image", "mime_type": mime_for(self.image.name), "data": data}
        ]
        if self.listing is not None:
            reply.append({"type": "text", "text": self.listing})
        return reply


def _has_listing_header(text: str) -> bool:
    return any(is_header(line) for line in text.splitlines())


def session_frames(session_dir: Path) -> list[Frame]:
    """Read screen views in the order their tool results were recorded."""
    if not (session_dir / "events.jsonl").is_file():
        raise FileNotFoundError(
            f"no events.jsonl in {session_dir}. Select a session with recorded screen views."
        )
    frames: list[Frame] = []
    for rec in iter_jsonl(session_dir / "events.jsonl", '"tool_result"'):
        text, refs = rec.get("text"), rec.get("images")
        if rec.get("event") != "tool_result" or not isinstance(refs, list) or not refs:
            continue
        if not isinstance(text, str):
            continue
        name = rec.get("name")
        listing: str | None = text
        if isinstance(name, str) and name in gesture_vocab.SCREEN_VIEW_TOOLS:
            if not _has_listing_header(text):
                listing = None
        elif not is_screen(text):
            continue
        _append_frame(frames, session_dir, refs[0], listing)
    return frames


def _append_frame(
    frames: list[Frame],
    session_dir: Path,
    ref: object,
    listing: str | None,
) -> None:
    if frames:
        previous = frames[-1]
        if previous.listing == listing and is_screen(listing or ""):
            return
    image = resolve_image(session_dir, ref)
    if image is not None:
        frame = Frame(image, listing)
        if not frames or frames[-1] != frame:
            frames.append(frame)


class MockSession:
    """`Session` over recorded frames. Never dials anything. `call_tool`
    is the MCP-shaped door (blocks out), so a driver lent the session
    via `drive` — a stepped playbook node — walks the frames the way a
    session's actions once did."""

    def __init__(self, frames: list[Frame], label: str) -> None:
        if not frames:
            raise ValueError(f"{label}: no screen views recorded")
        self.frames = frames
        self.label = label
        self.idx = 0
        # Lent to a driver: manual gestures answer busy meanwhile, the
        # one-rig rule the real session keeps with its lock.
        self._lock = asyncio.Lock()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @property
    def mcp_url(self) -> str:
        return f"mock:{self.label}"

    def state(self) -> dict[str, object]:
        return {"connected": True, "mcp_url": self.mcp_url, "tools": sorted(MOCK_TOOLS)}

    async def act(self, tool: str, args: dict[str, object]) -> ViewReply:
        async with self._lock:
            return view_reply(await self.call_tool(tool, args))

    async def drive[T](self, job: ClientJob[T]) -> T:
        async with self._lock:
            return await job(self)

    async def call_tool(
        self, tool: str, args: dict[str, object] | None = None
    ) -> list[McpBlock]:
        args = args or {}
        if tool not in MOCK_TOOLS:
            raise unpublished(tool)
        if tool == gesture_vocab.SEND_TO_CLIPBOARD:
            return [{"type": "text", "text": f"(mock) copied {args.get('text', '')!r}"}]
        if tool == gesture_vocab.PEEK:
            return self.frames[self.idx].blocks()
        index = (self.idx + 1) % len(self.frames)
        view = self.frames[index].blocks()
        self.idx = index
        text = (
            f"(mock) {tool} {json.dumps(args, ensure_ascii=False)} | "
            f"frame {self.idx + 1}/{len(self.frames)}"
        )
        return [{"type": "text", "text": text}, *view]

    async def close(self) -> None:
        return None
