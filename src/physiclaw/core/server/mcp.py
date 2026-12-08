"""Build the MCP server with the shared phone-control instructions.

Read PHYSICLAW.md and expand its configuration tokens before sending the
instructions to clients at initialization. Tool-specific instructions live
with the tools in server.tools.
"""

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from physiclaw import __version__
from physiclaw.common.doctrine import fill_tokens
from physiclaw.common.text import read_text

_PKG_ROOT = Path(__file__).resolve().parents[2]
_INSTRUCTIONS = fill_tokens(
    "PHYSICLAW.md", read_text(_PKG_ROOT / "agent" / "context" / "PHYSICLAW.md")
)


def build_mcp() -> MCPServer:
    """Create a server with instructions loaded and no tools or routes registered."""
    return MCPServer("physiclaw", instructions=_INSTRUCTIONS, version=__version__)


mcp = build_mcp()
