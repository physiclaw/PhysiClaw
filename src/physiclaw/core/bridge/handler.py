"""Starlette route handlers for the LAN bridge.

These are async functions invoked by the MCP server to serve the phone
bridge page, accept screenshot uploads, handle clipboard confirmations,
and report calibration touch events.
"""

import json
import logging
import math
import time

from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse

from physiclaw.core.bridge.calib import CalibrationState
from physiclaw.core.bridge.page import PageState
from physiclaw.core.bridge.state import BridgeState

log = logging.getLogger(__name__)

# Upload guard rails (see handle_screenshot_upload). An iPhone screenshot
# PNG is 2–8 MiB; 10 MiB is generous headroom, small enough that a
# malicious poster can't balloon the process.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024
_IMAGE_MAGICS = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")  # PNG, JPEG


async def json_or_none(request: Request, *, allow_empty: bool = False) -> dict | None:
    """Read a bounded JSON object; return None for malformed input.

    Only an absent body can opt into defaults with ``allow_empty``. Invalid
    JSON and non-object values must never select a default hardware action.
    Bound the stream itself, including requests without Content-Length.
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


async def handle_phone_state(request, phone: PageState):
    """GET /api/bridge/state — unified poll endpoint for the phone page."""
    phone.bridge.poll()  # keep connected status alive in both modes
    if request.client:
        # A live poll marks its IP upload-eligible (a TTL'd set — every
        # recent poller, not just the latest) and is the freshest "this
        # is the phone" signal, so it follows a DHCP change at once.
        phone.bridge.note_phone_ip(request.client.host)
    return JSONResponse(phone.get_state())


async def handle_clipboard_copied(request, bridge: BridgeState):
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


async def handle_screen_dimension(request, cal: CalibrationState):
    """POST /api/bridge/screen-dimension — phone sends screen dimensions on load."""
    body = await json_or_none(request)
    if body is None:
        return _request_error("invalid JSON body")
    try:
        if any(
            isinstance(body.get(k), bool)
            for k in (
                "screen_width",
                "screen_height",
                "viewport_width",
                "viewport_height",
            )
        ):
            raise ValueError("boolean dimension")
        dim = {
            "width": int(body.get("screen_width", 0)),
            "height": int(body.get("screen_height", 0)),
            "viewport_width": int(body.get("viewport_width", 0)),
            "viewport_height": int(body.get("viewport_height", 0)),
        }
        if not all(math.isfinite(v) for v in dim.values()):
            raise ValueError("nonfinite dimension")
    except (TypeError, ValueError, OverflowError):
        return _request_error("dimension fields must be numbers")
    if any(v <= 0 for v in dim.values()):
        # A missing key int()s to 0 and a backgrounded tab reports a zero
        # viewport — either would overwrite valid calibration geometry
        # with zeros, stickily (has_device_info stays true). Reject.
        return _request_error("dimension fields must all be positive")
    with cal.lock:
        cal.screen_dimension = dim
    log.info(
        f"Bridge device: {dim['width']}×{dim['height']}pt, "
        f"viewport {dim['viewport_width']}×{dim['viewport_height']}pt"
    )
    return JSONResponse({"ok": True})


async def handle_screenshot_upload(request, bridge: BridgeState):
    """POST /api/bridge/screenshot — iOS Shortcut uploads a screenshot.

    Accepts raw image body (PNG or JPEG). The iOS Shortcut action is:
    "Get Contents of URL" with method POST, body = screenshot image.

    Guarded three ways (defence for the one LAN route that injects data
    into the vision pipeline):
      - arming window — only accepted while a consumer is expecting an
        upload (`BridgeState.upload_armed`), so an idle server ignores it;
      - phone-IP set — must come from a recently-seen poller IP (TTL'd
        set, trust-on-first-use when empty, loopback exempt; see
        `BridgeState.upload_ip_allowed`);
      - size cap + magic bytes — streamed with a hard cap so an oversized
        body is cut off instead of buffered, and must look like PNG/JPEG.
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


async def handle_recent_screenshots(request, bridge: BridgeState):
    """GET /api/bridge/recent-screenshots?n=10 — last N raw uploads as base64,
    oldest→newest."""
    import base64

    try:
        n = int(request.query_params.get("n", "10"))
    except ValueError:
        n = 10
    shots = bridge.recent_screenshots(n)
    return JSONResponse(
        {"screenshots": [base64.b64encode(s).decode("ascii") for s in shots]}
    )


async def handle_clipboard_fetch(request, bridge: BridgeState):
    """GET /api/bridge/clipboard — iOS Shortcut fetches the current bridge text.

    Returns the text as plain text (so the Shortcut can write it directly to
    the clipboard) and marks the bridge as copied so bridge_tap() unblocks.
    Returns 204 if no text is queued.

    Deliberately NOT gated by the phone-IP set: this flow needs no
    /bridge page open at all (BridgeState flow 2), so the phone may not
    be a recent poller. Any client on the trusted LAN can fetch this text;
    see the bridge trust model in ``server/planes.py``.
    """
    text = bridge.fetch_text()
    if text is None:
        return PlainTextResponse("", status_code=204)
    # Defence-in-depth: some upstream paths (mis-typed sequence args) could
    # slip a non-string through. str()-coerce rather than crash the handler.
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


async def handle_mode_switch(request, phone: PageState, locked):
    """POST /api/bridge/switch — switch the phone page between bridge and calibrate modes.

    Body: {"mode": "bridge"} or {"mode": "calibrate", "phase": "<phase>", ...phase_kwargs}
    """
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


async def handle_calib_touch(request, cal: CalibrationState):
    """POST /api/bridge/touch — page reports a touch event.

    Body: {"clientX": float, "clientY": float, "phase_id": int} from
    bridge.html. The coordinates use viewport CSS pixels; phase_id identifies
    the polled visual target. Stale targets/collections return 409. The
    viewport shift is measured during pre-cal (which
    always runs before any touch-driven step), so we convert directly to
    screenshot 0-1 coords and attach them as x, y.

    Phase-gated — touches feed the affine fits that steer the arm, so a
    poisoned stream would yield a calibration that taps off-panel: a
    report is only accepted while a calibration visual is on screen
    (`cal.phase != "idle"`); an idle server has no step collecting
    touches, so the report is a state conflict. (Deliberately NOT
    IP-gated: the phase gate is the operative defence here — the
    single-IP pin this route once dodged, which flip-flopped between
    two open /bridge tabs, is gone, but the exemption stays.)
    """
    touch_token = cal.touch_token()
    if touch_token is None:
        log.debug("Bridge: calibration touch rejected — no step waiting (idle)")
        return _request_error("no calibration step waiting for touches", 409)
    body = await json_or_none(request)
    if body is None:
        return _request_error("invalid JSON body")
    # Checked again when the touch is committed: a poll can show an older
    # target even when the HTTP request itself starts after the phase changed.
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
        # Touch arrived before pre-cal measured the shift — a state
        # conflict, not a malformed request.
        return _request_error(str(e), 409)
    if not (0 <= body["x"] <= 1 and 0 <= body["y"] <= 1):
        return _request_error("touch coordinates exceed the screenshot range")
    if not cal.report_touch(body, touch_token=touch_token, phase_id=body["phase_id"]):
        return _request_error("calibration step changed", 409)
    return JSONResponse({"ok": True})
