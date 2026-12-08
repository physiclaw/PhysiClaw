"""Expose the PhysiClaw MCP server and its HTTP applications.

``server.app`` assembles the tools and routes. The server can start before
devices are connected. Open ``/setup-hardware`` on the control server to
connect and calibrate the rig.
"""

from physiclaw.core.server.app import build_apps, physiclaw, shutdown
from physiclaw.core.server.mcp import mcp

__all__ = ["build_apps", "mcp", "physiclaw", "shutdown"]
