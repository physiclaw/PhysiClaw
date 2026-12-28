"""Verify MCP initialization and the tool call boundary."""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent

from physiclaw.contract.observation import OBSERVATION_META
from physiclaw.core.server.mcp import _INSTRUCTIONS, mcp, tool_boundary


def test_mcp_is_mcpserver_instance() -> None:
    assert isinstance(mcp, MCPServer)


def test_mcp_instance_name() -> None:
    """The name appears in the client-side tool catalog as the prefix."""
    assert mcp.name == "physiclaw"


def test_instructions_are_rendered_from_disk() -> None:
    from physiclaw.common.doctrine import fill_tokens

    expected = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "physiclaw"
        / "agent"
        / "context"
        / "PHYSICLAW.md"
    )
    assert (
        fill_tokens("PHYSICLAW.md", expected.read_text(encoding="utf-8"))
        == _INSTRUCTIONS
    )


def test_instructions_render_engine_thresholds() -> None:
    from physiclaw.common.config import CONFIG

    assert f"press #{CONFIG.engine.same_target_block}" in _INSTRUCTIONS


def test_instructions_non_empty() -> None:
    assert _INSTRUCTIONS.strip() != ""
    assert len(_INSTRUCTIONS) > 100


def test_instructions_contain_no_unrendered_tokens() -> None:
    # The renderer warns about unknown tokens and leaves them in the text.
    assert "{{" not in _INSTRUCTIONS


def test_server_reports_the_package_version() -> None:
    from physiclaw import __version__

    assert mcp.version == __version__


async def test_boundary_does_not_invent_missing_camera_timing(observation_blocks):
    original = observation_blocks()[0]
    metadata = original["_meta"][OBSERVATION_META]
    image = ImageContent(
        type="image",
        data=original["data"],
        mime_type="image/jpeg",
        _meta={OBSERVATION_META: metadata, "other": {"value": 1}},
    )

    @tool_boundary
    async def camera_view():
        return [image]

    result = await camera_view()
    assert result[0].meta[OBSERVATION_META]["observed_after"] is None
    assert result[0].meta["other"] == {"value": 1}
