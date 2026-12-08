"""Run the MCP server, phone bridge, and setup endpoints for an external client
without starting the built-in agent.
"""

from typing import Annotated

import typer

from physiclaw.cli.server import (
    HotStartOption,
    IconsOption,
    OCROption,
    WarmStartOption,
    server,
)
from physiclaw.common.config import CONFIG


def mcp(
    port: Annotated[
        int, typer.Option("--port", help="MCP server port.")
    ] = CONFIG.server.port,
    host: Annotated[
        str, typer.Option("--host", help="Bind address.")
    ] = CONFIG.server.host,
    verbose: Annotated[
        bool,
        typer.Option("-v", "--verbose", help="Show detailed debug output."),
    ] = False,
    warm_start: WarmStartOption = False,
    hot_start: HotStartOption = False,
    cam_index: Annotated[
        int | None,
        typer.Option(
            "--cam-index",
            help="Camera index override for --warm-start / --hot-start "
            "(default: value stored in the bundle).",
        ),
    ] = None,
    no_setup_hardware: Annotated[
        bool,
        typer.Option(
            "--no-setup-hardware",
            help="Don't auto-open the browser hardware-setup wizard on start.",
        ),
    ] = False,
    *,
    ocr: OCROption = True,
    icons: IconsOption = True,
) -> None:
    """Run the MCP server only — your own agent drives, no built-in runtime.

    Connect an external MCP client (Claude Code, Claude Desktop, …) to the
    logged /mcp URL. Same as ``physiclaw server --no-runtime``; like every
    server mode it owns the arm, so only one can run per machine.
    """
    server(
        port=port,
        host=host,
        verbose=verbose,
        no_runtime=True,
        ocr=ocr,
        icons=icons,
        warm_start=warm_start,
        hot_start=hot_start,
        cam_index=cam_index,
        no_setup_hardware=no_setup_hardware,
    )
