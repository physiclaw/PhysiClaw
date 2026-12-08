"""``physiclaw auto`` — start the server and calibrate hands-free.

Runs the MCP server with the desktop hardware-setup wizard disabled. As
soon as the phone opens ``/bridge``, calibration runs unattended — the same
flow as ``physiclaw setup hardware --auto``, but triggered by the phone
connecting rather than an operator at the terminal.
"""

from typing import Annotated

import typer

from physiclaw.cli.server import server
from physiclaw.common.config import CONFIG


def auto(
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
) -> None:
    """Start the server and calibrate automatically when the phone bridge connects.

    Seat the rig and open /bridge on the phone. No desktop wizard is needed.
    """
    from physiclaw.core.bridge import bridge_base_urls

    primary, fallback = bridge_base_urls(port)
    url = f"{primary}/bridge"
    if primary != fallback:
        url += f"  (or {fallback}/bridge)"
    # Show the address before server startup logs can scroll it out of view.
    print(f"\n  Open on the phone: {url}")
    try:
        ans = input("  Ready? [y/n] ")
    except EOFError:
        ans = ""  # non-interactive stdin (e.g. a service) — proceed
    if ans.strip().lower() not in ("", "y", "yes"):
        raise typer.Exit()

    server(port=port, host=host, verbose=verbose, auto_calibrate=True)
