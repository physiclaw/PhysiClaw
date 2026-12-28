"""Run browser gestures through the registered MCP tools.

A frame ID identifies the displayed image. A generation groups idle frames
between rig operations. Input requires a recent frame from the current
generation, even when the stream continues during motion.
"""

import asyncio
import logging
import secrets
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

from physiclaw.common import gesture_vocab as gv
from physiclaw.common.assets import STATIC_DIR
from physiclaw.common.bbox import bbox_on_screen
from physiclaw.core.bridge.handler import json_or_none
from physiclaw.core.orchestration import gestures
from physiclaw.core.orchestration.clipboard import ClipboardSyncError
from physiclaw.core.orchestration.perception import Preview
from physiclaw.core.orchestration.rig import ArmParkError, RigBusyError
from physiclaw.core.server.video import (
    MJPEG_END,
    STREAM,
    VideoResponse,
    VideoStream,
    jpeg_part,
)

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from physiclaw.core import PhysiClaw
    from physiclaw.core.hardware.frame_reader import PublishedFrame
    from physiclaw.core.orchestration.rig import RigRevision
    from physiclaw.core.server.planes import RouteRegistrar

log = logging.getLogger(__name__)

MAX_FRAME_AGE = 2.0
_NO_CACHE = {"Cache-Control": "no-store"}
_ACTIONS = {
    **{name: {"bbox"} for name in gv.PRESS_TOOLS},
    gv.SWIPE: set(gv.SWIPE_FIELDS),
    gv.HOME_SCREEN: set(),
    gv.GO_BACK: set(),
    gv.SEND_TO_CLIPBOARD: {"text"},
}
_ACTION_ERRORS: dict[type[BaseException], tuple[str, int]] = {
    RigBusyError: ("busy", 409),
    gestures.AssistiveTouchConflict: ("blocked", 409),
    ArmParkError: ("park_failed", 503),
    ClipboardSyncError: ("clipboard_unconfirmed", 503),
}


# The browser previews the fixed path the arm follows for Home and Back.
_NAVIGATION_SWIPES = {
    name: {"bbox": step.bbox, "direction": step.direction, "size": step.size}
    for name, steps in (
        (gv.HOME_SCREEN, gestures.HOME_SCREEN),
        (gv.GO_BACK, gestures.GO_BACK),
    )
    if len(steps) == 1
    for step in steps
    if isinstance(step, gestures.Swipe)
}


class _Rejected(ToolError):
    def __init__(self, code: str, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.status = status

    def response(self) -> JSONResponse:
        return JSONResponse(
            {"error": str(self), "code": self.code}, self.status, headers=_NO_CACHE
        )


class PhoneControl:
    """Issue short-lived frame IDs and translate browser input to MCP calls."""

    def __init__(self, mcp: "MCPServer", phone: "PhysiClaw") -> None:
        self._mcp = mcp
        self._phone = phone
        self._frame_lock = threading.Lock()
        self._frame_revision = phone.rig.revision
        self._meter_revision: int | None = None
        # Accept the displayed frame even if a newer preview is in flight.
        self._frames: deque[tuple[str, float]] = deque(maxlen=64)
        self._session = secrets.token_urlsafe(9)
        self._video = VideoStream(self._capture)

    async def status(self) -> dict[str, object]:
        """Return the rig state and, when ready, the MCP stream descriptor."""
        with self._frame_lock:
            state: dict[str, object] = {
                "ready": self._ready(),
                "busy": self._phone.rig.busy,
                "frame_max_age_ms": int(MAX_FRAME_AGE * 1000),
                "clipboard_max_chars": gv.CLIPBOARD_MAX_CHARS,
                "swipe_sizes": gv.SWIPE_DISTANCES,
                "navigation_swipes": _NAVIGATION_SWIPES,
            }
        if state["ready"]:
            state["stream"] = (await self._call_tool(gv.STREAM, {})).structured_content
        return state

    async def dispatch(self, payload: dict[str, object]) -> str:
        """Run one MCP action and return its expected idle generation."""
        args = payload.copy()
        action = args.pop("action", None)
        frame_id = args.pop("frame", None)
        if (
            not isinstance(frame_id, str)
            or not isinstance(action, str)
            or action not in _ACTIONS
            or args.keys() - _ACTIONS[action]
            or ("bbox" in _ACTIONS[action] and not bbox_on_screen(args.get("bbox")))
        ):
            raise _Rejected("invalid", "Invalid phone action or arguments.", 400)
        if self._phone.rig.busy:
            raise _Rejected("busy", "Wait for the current operation to finish.")
        # Another operation could advance the revision before the MCP call returns.
        with self._frame_lock:
            self._require_frame(frame_id)
            expected_revision = self._frame_revision.next_number
            generation = self._generation(expected_revision)

        def recheck() -> None:
            # Runs in the MCP worker with the rig lock held, before movement.
            with self._frame_lock:
                self._require_frame(frame_id)

        if action in gv.GESTURE_TOOLS:
            args["observe"] = "none"
        with self._phone.action_guard(check=recheck):
            await self._call_tool(action, args)
        with self._frame_lock:
            if self._phone.rig.revision.number == expected_revision:
                self._meter_revision = expected_revision
        return generation

    async def _call_tool(self, name: str, args: dict[str, object]) -> CallToolResult:
        """Map MCP failures to HTTP status codes and browser error codes."""
        try:
            result = await self._mcp.call_tool(name, args)
        except ToolError as exc:
            # Both the tool wrapper and the SDK can wrap the original exception.
            cause: BaseException = exc
            while isinstance(cause, ToolError) and cause.__cause__ is not None:
                cause = cause.__cause__
            if isinstance(cause, _Rejected):
                raise cause from None
            if isinstance(cause, ValidationError):
                raise _Rejected("invalid", "Invalid action arguments.", 400) from exc
            failure = _ACTION_ERRORS.get(type(cause))
            if failure is not None:
                code, status = failure
                raise _Rejected(code, str(cause), status) from exc
            raise _Rejected("failed", str(exc), 503) from exc
        if not isinstance(result, CallToolResult) or result.is_error:
            raise _Rejected("failed", f"Could not complete {name}.", 503)
        return result

    def frame(self) -> Response:
        sample = self._capture()
        headers = {**_NO_CACHE, **self._frame_headers(sample)}
        return Response(sample.jpeg, media_type="image/jpeg", headers=headers)

    async def stream(self, *, head: bool) -> Response:
        """Validate the first frame before sending response headers."""
        first = await self._video.latest()
        with self._frame_lock:
            self._age(first)
        headers = {**_NO_CACHE, "X-Accel-Buffering": "no"}
        if head:
            return Response(media_type=STREAM.media_type, headers=headers)
        return VideoResponse(
            self._parts(first), media_type=STREAM.media_type, headers=headers
        )

    async def _parts(self, first: Preview) -> AsyncIterator[bytes]:
        try:
            async for sample in self._video.frames(first):
                yield jpeg_part(sample.jpeg, self._frame_headers(sample))
        except _Rejected:
            # After the headers are sent, a failure ends the multipart response.
            pass
        yield MJPEG_END

    def _ready(self) -> bool:
        ready = self._phone.rig.ready
        if not ready:
            if self._frames:
                self._session = secrets.token_urlsafe(9)
                self._frames.clear()
            self._meter_revision = None
        return ready

    def _generation(self, revision: int) -> str:
        """Scope revision numbers to the current control session."""
        return f"{self._session}.{revision}"

    def _require_ready(self) -> None:
        if not self._ready():
            raise _Rejected("not_ready", "Complete hardware setup first.", 503)

    def _require_frame(self, token: str) -> None:
        """Check the displayed frame while holding the frame lock."""
        self._require_ready()
        if self._frame_revision == self._phone.rig.revision:
            now = time.time()
            for key, stamp in reversed(self._frames):
                if key == token and 0 <= now - stamp <= MAX_FRAME_AGE:
                    return
        raise _Rejected("stale", "Refresh the phone view before acting.")

    def _meter(self, sample: "PublishedFrame") -> None:
        """Reuse the first idle preview after an action for the exposure check."""
        with self._frame_lock:
            if self._meter_revision is None:
                return
            revision = self._idle_revision(sample.published_at)
            if revision is None:
                return
            expected_revision = self._meter_revision
            self._meter_revision = None
            if (
                revision.number != expected_revision
                or time.time() - revision.finished_at > MAX_FRAME_AGE
            ):
                return
        self._phone.perception.check_preview_exposure(
            sample.frame, parked_revision=expected_revision
        )

    def _capture(self, previous_at: float | None = None) -> Preview:
        """Capture a preview without acquiring the rig lock or moving the arm."""
        with self._frame_lock:
            self._require_ready()
        try:
            return self._phone.perception.preview(
                previous_at=previous_at, on_frame=self._meter
            )
        except Exception as exc:
            log.debug("Phone preview unavailable", exc_info=True)
            raise _Rejected("failed", "Camera frame unavailable.", 503) from exc

    def _age(self, sample: Preview) -> float:
        """Check readiness and frame age while holding the frame lock."""
        self._require_ready()
        age = time.time() - sample.published_at
        if not 0 <= age <= MAX_FRAME_AGE:
            raise _Rejected("stale", "Waiting for a new camera frame.")
        return age

    def _idle_revision(self, published_at: float) -> "RigRevision | None":
        """Return the revision only for frames published after the rig became idle."""
        rig = self._phone.rig
        if rig.busy:
            return None
        revision = rig.revision
        return revision if published_at > revision.finished_at else None

    def _frame_id(self, published_at: float) -> str:
        """Share one ID per publication across all viewers in this generation."""
        for token, stamp in reversed(self._frames):
            if stamp == published_at:
                return token
        token = secrets.token_urlsafe(12)
        self._frames.append((token, published_at))
        return token

    def _frame_headers(self, sample: Preview) -> dict[str, str]:
        """Issue frame IDs only for actionable previews."""
        with self._frame_lock:
            age = self._age(sample)
            headers = {"X-Frame-Age-Ms": str(round(age * 1000))}
            revision = self._idle_revision(sample.published_at)
            if revision is None:
                headers["X-Frame-Busy"] = "1"
                return headers
            if self._frame_revision != revision:
                self._frames.clear()
                self._frame_revision = revision
            headers["X-Frame-Generation"] = self._generation(revision.number)
            headers["X-Frame-Id"] = self._frame_id(sample.published_at)
            return headers


def register(mcp: "MCPServer", phone: "PhysiClaw") -> None:
    """Serve Phone Control and its API on the same listener as /mcp."""
    routes: RouteRegistrar = mcp
    control = PhoneControl(mcp, phone)

    @routes.custom_route("/control", methods=["GET"])
    async def page(request: Request) -> Response:
        return FileResponse(
            STATIC_DIR / "control" / "control.html",
            media_type="text/html",
            headers={**_NO_CACHE, "X-Frame-Options": "DENY"},
        )

    @routes.custom_route("/api/control/status", methods=["GET"])
    async def status(request: Request) -> Response:
        try:
            return JSONResponse(await control.status(), headers=_NO_CACHE)
        except _Rejected as exc:
            return exc.response()

    @routes.custom_route("/api/control/frame", methods=["GET"])
    async def frame(request: Request) -> Response:
        try:
            return await asyncio.to_thread(control.frame)
        except _Rejected as exc:
            return exc.response()

    @routes.custom_route(STREAM.url, methods=["GET"])
    async def stream(request: Request) -> Response:
        try:
            return await control.stream(head=request.method == "HEAD")
        except _Rejected as exc:
            return exc.response()

    @routes.custom_route("/api/control/action", methods=["POST"])
    async def action(request: Request) -> Response:
        try:
            generation = await control.dispatch(await json_or_none(request) or {})
            return JSONResponse(
                {"ok": True}, headers={**_NO_CACHE, "X-Frame-Generation": generation}
            )
        except HTTPException as exc:
            return _Rejected("invalid", exc.detail, exc.status_code).response()
        except _Rejected as exc:
            return exc.response()
