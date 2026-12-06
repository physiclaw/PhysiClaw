"""The installed CLI must explain first-run setup without importing CAD."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

ENTRYPOINT = """\
from importlib.metadata import distribution
from unittest.mock import patch
import sys
entry = next(e for e in distribution('physiclaw').entry_points if e.name == 'physiclaw')
try:
    # Stop at the first network bind. The CLI and fresh configuration up
    # to this point are real, and this smoke test needs no listening socket.
    with (
        patch("physiclaw.cli.server._port_in_use", return_value=False),
        patch("physiclaw.cli.server._open_listener", side_effect=SystemExit(42)),
    ):
        entry.load()()
finally:
    assert not {'build123d', 'OCP'} & sys.modules.keys()
"""


@pytest.mark.parametrize(
    "model", [None, "openai/gpt-5"], ids=["missing-model", "selected-model"]
)
@pytest.mark.parametrize("argv", [[], ["mcp"]], ids=["default", "explicit-mcp"])
def test_fresh_mcp_cli_reaches_listener_without_vision_setup(
    physiclaw_home, model, argv
):
    env = {
        **{k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")},
        "PHYSICLAW_HOME": str(physiclaw_home),
        "PHYSICLAW_MODEL": model or "",
    }

    result = subprocess.run(
        [sys.executable, "-c", ENTRYPOINT, *argv],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )

    assert result.returncode == 42, result.stdout + result.stderr
    assert ("No provider API key configured" in result.stderr) is (not argv)
    assert ("Starting MCP-only" in result.stderr) is (not argv)
    assert "physiclaw setup local-vision-model" not in result.stderr
    assert "Cannot start PhysiClaw: no model configured" not in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    assert not (physiclaw_home / "run" / "server.json").exists()


def test_unsupported_config_reports_recovery_before_startup(physiclaw_home):
    path = physiclaw_home / "config.toml"
    original = b'[server]\nport = 9123\n[provider]\nname = "qwen"\n'
    path.write_bytes(original)

    result = subprocess.run(
        [sys.executable, "-c", ENTRYPOINT],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )

    assert result.returncode == 1
    assert "unknown key(s) in [provider]" in result.stderr
    assert "physiclaw config edit" in result.stderr
    assert "Traceback" not in result.stderr
    assert path.read_bytes() == original
    assert not (physiclaw_home / "backups").exists()
