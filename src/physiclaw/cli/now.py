"""Start the server using saved calibration and the assumed park position.

Hot start skips the bridge wait and on-screen target checks.
"""

from typing import Annotated

import typer

from physiclaw.cli.server import server
from physiclaw.common.config import CONFIG


def now(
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
    cam_index: Annotated[
        int | None,
        typer.Option(
            "--cam-index",
            help="Camera index override (default: value stored in the bundle).",
        ),
    ] = None,
) -> None:
    """Start the server with saved calibration and skip the on-screen target checks.

    Use this only if the stylus is at its off-screen park position and the rig has not
    moved.
    """
    server(
        port=port,
        host=host,
        verbose=verbose,
        hot_start=True,
        cam_index=cam_index,
    )
