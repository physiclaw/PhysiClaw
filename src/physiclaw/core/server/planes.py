"""Separate desktop control and phone traffic into two ASGI applications.

The control listener defaults to loopback. It serves MCP, setup and arm
control. An explicit wildcard bind exposes these routes on the LAN.
ControlGate checks the Host and browser origin for every control route.

The phone listener serves only the listed bridge routes and assumes a
trusted LAN. Neither listener requires credentials. Upload and phase
checks limit which data is accepted without verifying the sender's identity.
"""

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Protocol

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from physiclaw.common.control_gate import ControlGate as ControlGate

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

log = logging.getLogger(__name__)


# Only these routes may be registered on the phone listener. Check at
# assembly time so a control route cannot be exposed there by mistake.
PHONE_PLANE_PATHS = frozenset(
    {
        "/bridge",
        "/api/bridge/state",
        "/api/bridge/tapped",
        "/api/bridge/screen-dimension",
        "/api/bridge/screenshot",
        "/api/bridge/clipboard",
        "/api/bridge/touch",
    }
)


type _RouteHandler = Callable[[Request], Awaitable[Response]]


class RouteRegistrar(Protocol):
    def custom_route(
        self, path: str, methods: list[str]
    ) -> Callable[[_RouteHandler], _RouteHandler]: ...


class PhoneApp:
    """Collect the allowed phone routes and build their Starlette application."""

    def __init__(self) -> None:
        self._routes: list[Route] = []

    def custom_route(
        self, path: str, methods: list[str]
    ) -> Callable[[_RouteHandler], _RouteHandler]:
        if path not in PHONE_PLANE_PATHS:
            raise RuntimeError(
                f"refusing to expose {path!r} on the LAN phone plane — "
                "phone routes must be listed in planes.PHONE_PLANE_PATHS"
            )

        def deco(fn: _RouteHandler) -> _RouteHandler:
            self._routes.append(Route(path, endpoint=fn, methods=methods))
            return fn

        return deco

    def build(self) -> Starlette:
        return Starlette(routes=self._routes)


def build_control_app(mcp: "MCPServer", host: str = "127.0.0.1") -> ControlGate:
    """Wrap the MCP and control HTTP routes with host and browser-origin checks."""
    return ControlGate(mcp.streamable_http_app(host=host), host)


def build_bridge_app(phone_app: PhoneApp) -> Starlette:
    """Build the application that serves the allowed phone routes."""
    return phone_app.build()
