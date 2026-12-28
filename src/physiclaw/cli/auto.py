"""``physiclaw auto`` — start the server and calibrate hands-free.

Runs the MCP server with the desktop hardware-setup wizard disabled. As
soon as the phone opens ``/bridge``, calibration runs unattended — the same
flow as ``physiclaw setup hardware --auto``, but triggered by the phone
connecting rather than an operator at the terminal.
"""

import typer

from physiclaw.cli.server import HostOption, PortOption, VerboseOption, server
from physiclaw.common.config import CONFIG


def auto(
    port: PortOption = CONFIG.server.port,
    host: HostOption = CONFIG.server.host,
    verbose: VerboseOption = False,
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
