"""Start the server using saved calibration and the assumed park position.

Hot start skips the bridge wait and on-screen target checks.
"""

from physiclaw.cli.server import (
    CameraIndexOption,
    HostOption,
    PortOption,
    VerboseOption,
    server,
)
from physiclaw.common.config import CONFIG


def now(
    port: PortOption = CONFIG.server.port,
    host: HostOption = CONFIG.server.host,
    verbose: VerboseOption = False,
    cam_index: CameraIndexOption = None,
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
