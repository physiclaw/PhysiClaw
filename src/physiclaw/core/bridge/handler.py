"""Handle HTTP requests for bridge state, clipboard transfers, screenshots and calibration."""

import json
import logging
import math
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, cast

from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse

from physiclaw.core.bridge.calib import CalibrationState, Touch
from physiclaw.core.bridge.page import PageState
from physiclaw.core.bridge.state import BridgeState

log = logging.getLogger(__name__)

# Limit each incoming body before handing it to image or JSON processing.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024
_IMAGE_MAGICS = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")  # PNG, JPEG


async def json_or_none(
    request: Request, *, allow_empty: bool = False
) -> dict[str, Any] | None:
    """Read a JSON object from the request. Raise HTTP 413 if it exceeds the size limit.

    Malformed input, non-object values and disconnects return None. An empty
    body returns an empty dict only when ``allow_empty`` is enabled.
    """
    data = bytearray()
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_JSON_BYTES:
                raise HTTPException(status_code=413, detail="JSON body too large")
            data.extend(chunk)
    except ClientDisconnect:
        return None
    if not data and allow_empty:
        return {}
    try:
        body = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


def _request_error(msg: str, status_code: int = 400) -> JSONResponse:
    log.info(
        "Phone bridge request rejected: %s",
        msg,
        extra={"event": "bridge.request_rejected", "http_status": status_code},
    )
    return JSONResponse({"error": msg}, status_code=status_code)


async def handle_phone_state(request: Request, phone: PageState) -> JSONResponse:
    """GET /api/bridge/state — unified poll endpoint for the phone page."""
    phone.bridge.poll()  # keep connected status alive in both modes
    if request.client:
        # Remember recent pollers so the phone can still upload after an address change.
        phone.bridge.note_phone_ip(request.client.host)
    return JSONResponse(phone.get_state())


async def handle_clipboard_copied(
    request: Request, bridge: BridgeState
) -> JSONResponse:
    """POST /api/bridge/tapped — phone confirms text was copied to clipboard.

    Body: {"text_id": int}, from the poll that supplied the copied text.
    Stale acknowledgements return 409 without confirming the current text.

    This route relies on the trusted LAN described in ``server/planes.py``;
    the text ID identifies the operation, not an authenticated sender."""
    body = await json_or_none(request)
    if body is None or type(body.get("text_id")) is not int:
        return _request_error("text_id must be an integer from the phone state")
    if not bridge.mark_clipboard_copied(body["text_id"]):
        return _request_error("clipboard text changed", 409)
    log.debug("Clipboard copied", extra={"event": "bridge.clipboard_copied"})
    return JSONResponse({"ok": True})


async def handle_screen_dimension(
    request: Request, cal: CalibrationState
) -> JSONResponse:
    """POST /api/bridge/screen-dimension — phone sends screen dimensions on load."""
    body = await json_or_none(request)
    if body is None:
        return _request_error("invalid JSON body")

    def dimension(key: str) -> int:
        value = body.get(key, 0)
        if isinstance(value, bool):
            raise ValueError("boolean dimension")
        size = int(value)
        if not math.isfinite(size):
            raise ValueError("nonfinite dimension")
        return size

    try:
        width = dimension("screen_width")
        height = dimension("screen_height")
        viewport_width = dimension("viewport_width")
        viewport_height = dimension("viewport_height")
    except (TypeError, ValueError, OverflowError):
        return _request_error("dimension fields must be numbers")
    if min(width, height, viewport_width, viewport_height) <= 0:
        # A missing key int()s to 0 and a backgrounded tab reports a zero
        # viewport — either would overwrite valid calibration geometry
        # with zeros, stickily (has_device_info stays true). Reject.
        return _request_error("dimension fields must all be positive")
    with cal.lock:
        cal.screen_dimension = {
            "width": width,
            "height": height,
            "viewport_width": viewport_width,
            "viewport_height": viewport_height,
        }
    log.info(
        f"Bridge device: {width}×{height}pt, "
        f"viewport {viewport_width}×{viewport_height}pt"
    )
    return JSONResponse({"ok": True})


async def handle_screenshot_upload(
    request: Request, bridge: BridgeState
) -> JSONResponse:
    """Accept a raw PNG or JPEG upload for the current screenshot request.

    Check that a consumer is waiting and that the sender is allowed by the
    bridge's IP policy. Limit the body size as it arrives and check its image
    signature. An upload that outlives its request cannot satisfy a later one.
    """
    ip = request.client.host if request.client else None
    upload_token = bridge.screenshot_upload_token()
    started = time.monotonic()
    log.debug(
        "Screenshot upload started from %s | armed=%s",
        ip,
        upload_token is not None,
        extra={"event": "bridge.screenshot_upload_started"},
    )
    if upload_token is None:
        log.debug(f"Bridge: screenshot upload rejected — not armed (from {ip})")
        return _request_error("no screenshot expected", 403)
    if not bridge.upload_ip_allowed(ip):
        log.warning(
            f"Bridge: screenshot upload rejected — unpinned IP {ip}",
            extra={
                "console_message": "Screenshot from an unrecognized phone rejected — reconnect the phone bridge"
            },
        )
        return _request_error("unrecognized sender", 403)

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        return _request_error("body too large", 413)
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            log.warning(f"Bridge: screenshot upload rejected — >{MAX_UPLOAD_BYTES}B")
            return _request_error("body too large", 413)
        chunks.append(chunk)
    data = b"".join(chunks)

    if not data:
        return _request_error("empty body")
    if not data.startswith(_IMAGE_MAGICS):
        log.warning("Bridge: screenshot upload rejected — not PNG/JPEG")
        return _request_error("not a PNG/JPEG image", 415)
    if not bridge.receive_screenshot(data, upload_token=upload_token):
        return _request_error("screenshot request expired", 409)
    log.debug(
        "Screenshot upload accepted from %s | bytes=%d elapsed_ms=%d",
        ip,
        len(data),
        round((time.monotonic() - started) * 1000),
        extra={"event": "bridge.screenshot_upload_accepted"},
    )
    return JSONResponse({"ok": True, "size": len(data)})


async def handle_recent_screenshots(
    request: Request, bridge: BridgeState
) -> JSONResponse:
    """Return the last n raw uploads as base64 strings, oldest first."""
    import base64

    try:
        n = int(request.query_params.get("n", "10"))
    except ValueError:
        n = 10
    shots = bridge.recent_screenshots(n)
    return JSONResponse(
        {"screenshots": [base64.b64encode(s).decode("ascii") for s in shots]}
    )


async def handle_clipboard_fetch(
    request: Request, bridge: BridgeState
) -> PlainTextResponse:
    """Return queued text to the iOS Shortcut, or HTTP 204 if the queue is empty.

    Fetching text acknowledges delivery to the bridge. Writing it to the
    clipboard is the shortcut's responsibility. The shortcut can run with
    the bridge page closed, so this endpoint accepts clients on the trusted
    LAN without requiring a recent page poll.
    """
    text = bridge.fetch_text()
    if text is None:
        return PlainTextResponse("", status_code=204)
    # Keep the plain-text response usable if an upstream caller queued a non-string.
    if not isinstance(text, str):
        log.info(
            "Non-string clipboard value (%s) — coercing",
            type(text).__name__,
            extra={"event": "bridge.clipboard_coerced"},
        )
        text = str(text)
    log.debug(
        "Clipboard fetched | characters=%d",
        len(text),
        extra={"event": "bridge.clipboard_fetched"},
    )
    return PlainTextResponse(text)


async def handle_mode_switch(
    request: Request,
    phone: PageState,
    locked: Callable[[], AbstractContextManager[None]],
) -> JSONResponse:
    """Switch the phone page to bridge mode or request a named calibration phase."""
    body = await json_or_none(request)
    if body is None:
        return _request_error("invalid JSON body")
    mode = body.get("mode")
    if mode not in ("bridge", "calibrate"):
        return _request_error("mode must be 'bridge' or 'calibrate'")
    kwargs = (
        {k: v for k, v in body.items() if k != "mode"} if mode == "calibrate" else {}
    )
    if mode == "calibrate" and not kwargs.get("phase"):
        return _request_error("phase required for calibrate mode")
    try:
        # Wizard previews share the phone display with the active setup step.
        # Read the request first, then acquire the rig only for the state change.
        with locked():
            phone.set_mode(mode, **kwargs)
    except ValueError as e:
        return _request_error(str(e))
    except RuntimeError as e:
        return _request_error(str(e), 409)
    result = {"ok": True, "mode": mode}
    if mode == "calibrate":
        result["phase"] = kwargs["phase"]
    return JSONResponse(result)


async def handle_calib_touch(request: Request, cal: CalibrationState) -> JSONResponse:
    """Record a touch on the displayed target in normalized screenshot coordinates.

    The page sends viewport CSS pixels and the phase ID it last polled. Return
    409 if the viewport mapping is missing, no calibration is active, or the
    target or touch collection changed before the report could be recorded.
    """
    touch_token = cal.touch_token()
    if touch_token is None:
        log.debug("Bridge: calibration touch rejected — no step waiting (idle)")
        return _request_error("no calibration step waiting for touches", 409)
    body = await json_or_none(request)
    if body is None:
        return _request_error("invalid JSON body")
    # A page may still show an older target. Check its phase ID when storing the touch.
    if type(body.get("phase_id")) is not int:
        return _request_error("phase_id must be an integer from the phone state")
    try:
        if isinstance(body.get("clientX"), bool) or isinstance(
            body.get("clientY"), bool
        ):
            raise ValueError("boolean coordinate")
        cx, cy = float(body["clientX"]), float(body["clientY"])
        if not math.isfinite(cx) or not math.isfinite(cy):
            raise ValueError("nonfinite coordinate")
    except (KeyError, TypeError, ValueError, OverflowError):
        return _request_error("clientX/clientY must be numbers")
    try:
        body["x"], body["y"] = cal.viewport_to_screenshot_pct(cx, cy)
    except RuntimeError as e:
        # The viewport has no calibration yet. The coordinates themselves may be valid.
        return _request_error(str(e), 409)
    if not (0 <= body["x"] <= 1 and 0 <= body["y"] <= 1):
        return _request_error("touch coordinates exceed the screenshot range")
    if not cal.report_touch(
        cast(Touch, body), touch_token=touch_token, phase_id=body["phase_id"]
    ):
        return _request_error("calibration step changed", 409)
    return JSONResponse({"ok": True})
