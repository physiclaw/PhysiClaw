"""PageState — coordinates mode switching between bridge and calibration."""

import logging
import threading
from typing import Unpack

from physiclaw.core.bridge.calib import CalibrationState, PhaseOptions
from physiclaw.core.bridge.state import CAL_UPLOAD_WINDOW_SECONDS, BridgeState

log = logging.getLogger(__name__)


class PageState:
    """Coordinates mode switching between calibration and bridge on one page.

    The phone runs a single page that can display calibration UI or bridge UI.
    The server controls which mode is active.
    """

    def __init__(self, bridge: BridgeState, cal: CalibrationState) -> None:
        self.bridge = bridge
        self.cal = cal
        self.lock = threading.Lock()
        self.mode: str = "bridge"  # "calibrate" or "bridge"

    def set_mode(
        self, mode: str, phase: str | None = None, **phase_kwargs: Unpack[PhaseOptions]
    ) -> None:
        with self.lock:
            if mode == "calibrate" and phase:
                # Validate the phase BEFORE flipping the mode: set_phase
                # raises on an unknown phase, and a mode already mutated
                # would strand the phone page in calibrate with a stale
                # phase and no upload arming (UI vanishes until the next
                # valid switch).
                self.cal.set_phase(phase, **phase_kwargs)
            if self.mode != mode:
                self.mode = mode
                log.info(f"Phone mode → {mode}")
            if mode == "calibrate":
                # Calibration asks the user to tap AssistiveTouch once;
                # open the upload window right away so an eager upload —
                # even one sent before the step's button is pressed —
                # is accepted instead of 403'd.
                self.bridge.arm_upload(CAL_UPLOAD_WINDOW_SECONDS)
            else:
                # Returning to bridge mode re-arms the touch gate: the
                # phase gate on /api/bridge/touch only rejects while
                # "idle", and without this reset the last step's phase
                # ("center", "dot", …) would leave the gate open for the
                # rest of the server's life.
                self.cal.set_phase("idle")

    def get_state(self) -> dict[str, object]:
        """Unified state for the phone page poll."""
        with self.lock:
            mode = self.mode
            state: dict[str, object] = {"mode": mode}
            state["has_device_info"] = self.cal.screen_dimension is not None
            if mode == "calibrate":
                state.update(self.cal.get_state())
            else:
                # The queued text rides the poll ON PURPOSE: the phone must
                # display it so the operator can see what's about to be pasted
                # and verify the paste matches. Like clipboard-fetch, this
                # exposes the text to clients on the trusted LAN (see
                # core/server/planes.py).
                state.update(self.bridge.clipboard_state())
            return state
