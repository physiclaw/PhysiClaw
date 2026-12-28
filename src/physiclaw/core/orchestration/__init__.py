"""Coordinate phone actions and camera observations.

``HardwareRig`` owns the connected devices, calibration and hardware lock.
``Perception`` acquires frames and detects screen elements. ``PhysiClaw``
combines them to perform gestures and report the outcome.
"""

from physiclaw.core.orchestration.observation import (
    GestureResult,
    ObservationMode,
    ViewResult,
)
from physiclaw.core.orchestration.orchestrator import PhysiClaw
from physiclaw.core.orchestration.perception import Perception
from physiclaw.core.orchestration.rig import HardwareRig

__all__ = [
    "GestureResult",
    "HardwareRig",
    "ObservationMode",
    "Perception",
    "PhysiClaw",
    "ViewResult",
]
