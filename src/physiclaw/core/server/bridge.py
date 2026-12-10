"""Register bridge HTTP routes on the control and phone listeners.

The control listener serves the QR page, recent uploads and mode switching.
The phone listener serves the bridge page, calibration reports and iOS Shortcuts.
"""

import logging
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import Response

from physiclaw.core.bridge import BridgeState, CalibrationState, PageState
from physiclaw.core.bridge.handler import (
    handle_calib_touch,
    handle_clipboard_copied,
    handle_clipboard_fetch,
    handle_mode_switch,
    handle_phone_state,
    handle_recent_screenshots,
    handle_screen_dimension,
    handle_screenshot_upload,
)
from physiclaw.core.server.planes import PhoneApp
from physiclaw.core.setup.pages import serve_bridge_page, serve_qr_page

if TYPE_CHECKING:
    from physiclaw.core.orchestration import HardwareRig
    from physiclaw.core.server.planes import RouteRegistrar

log = logging.getLogger(__name__)


def register(
    mcp: "RouteRegistrar",
    bridge: BridgeState,
    phone: PageState,
    rig: "HardwareRig",
) -> None:
    """Register the desktop bridge routes on the control listener, which defaults to loopback."""

    @mcp.custom_route("/api/bridge/qr", methods=["GET"])
    async def _qr(request: Request) -> Response:
        return await serve_qr_page(request)

    @mcp.custom_route("/api/bridge/recent-screenshots", methods=["GET"])
    async def _bridge_recent_screenshots(request: Request) -> Response:
        return await handle_recent_screenshots(request, bridge)

    @mcp.custom_route("/api/bridge/switch", methods=["POST"])
    async def _bridge_switch(request: Request) -> Response:
        return await handle_mode_switch(request, phone, rig.locked)


def register_phone(
    app: PhoneApp,
    bridge: BridgeState,
    calib: CalibrationState,
    phone: PageState,
) -> None:
    """Register the bridge page and phone-facing endpoints on the LAN listener."""

    @app.custom_route("/bridge", methods=["GET"])
    async def _phone_page(request: Request) -> Response:
        return await serve_bridge_page(request)

    @app.custom_route("/api/bridge/state", methods=["GET"])
    async def _phone_state(request: Request) -> Response:
        return await handle_phone_state(request, phone)

    @app.custom_route("/api/bridge/tapped", methods=["POST"])
    async def _bridge_tapped(request: Request) -> Response:
        return await handle_clipboard_copied(request, bridge)

    @app.custom_route("/api/bridge/screen-dimension", methods=["POST"])
    async def _bridge_screen_dimension(request: Request) -> Response:
        return await handle_screen_dimension(request, calib)

    @app.custom_route("/api/bridge/screenshot", methods=["POST"])
    async def _bridge_screenshot(request: Request) -> Response:
        return await handle_screenshot_upload(request, bridge)

    @app.custom_route("/api/bridge/clipboard", methods=["GET"])
    async def _bridge_clipboard(request: Request) -> Response:
        return await handle_clipboard_fetch(request, bridge)

    @app.custom_route("/api/bridge/touch", methods=["POST"])
    async def _calib_touch(request: Request) -> Response:
        return await handle_calib_touch(request, calib)
