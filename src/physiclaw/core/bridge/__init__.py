"""Exchange data between the phone and the server over the LAN.

The bridge queues clipboard text for the phone and receives screenshot
uploads from an iOS Shortcut. During calibration, the server selects the
targets to display and the phone reports touches and viewport dimensions.
"""

from physiclaw.core.bridge.calib import CalibrationState
from physiclaw.core.bridge.lan import bridge_base_urls, get_lan_ip, get_mdns_host
from physiclaw.core.bridge.page import PageState
from physiclaw.core.bridge.state import BridgeState

__all__ = [
    "bridge_base_urls",
    "get_lan_ip",
    "get_mdns_host",
    "BridgeState",
    "CalibrationState",
    "PageState",
]
