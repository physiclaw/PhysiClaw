"""Run MCP, Phone Control, hardware setup and the phone bridge without the built-in agent."""

from physiclaw.cli.server import (
    CameraIndexOption,
    HostOption,
    HotStartOption,
    IconsOption,
    NoSetupHardwareOption,
    OCROption,
    PortOption,
    VerboseOption,
    WarmStartOption,
    server,
)
from physiclaw.common.config import CONFIG


def mcp(
    port: PortOption = CONFIG.server.port,
    host: HostOption = CONFIG.server.host,
    verbose: VerboseOption = False,
    warm_start: WarmStartOption = False,
    hot_start: HotStartOption = False,
    cam_index: CameraIndexOption = None,
    no_setup_hardware: NoSetupHardwareOption = False,
    *,
    ocr: OCROption = True,
    icons: IconsOption = True,
) -> None:
    """Run MCP and Phone Control without the built-in agent.

    Open /control in a browser or connect your agent to /mcp. Both URLs
    appear in the terminal. This command is equivalent to
    `physiclaw server --no-runtime`. Only one server can use the arm at a time.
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
