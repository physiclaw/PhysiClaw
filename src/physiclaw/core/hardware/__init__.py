"""Physical device control for PhysiClaw.

GRBL stylus arm, OpenCV camera, and AssistiveTouch screenshot pipeline.
Knows nothing about the bridge, calibration, orchestration, or server
layers (enforced by tests/test_architecture.py). Two leaf dependencies
are deliberate: the exposure/focus policies consume ``core.vision``'s
pure quality metrics, and coordinate contracts come from
``core.geometry``.
"""

from typing import TYPE_CHECKING

from physiclaw.core.hardware.arm import StylusArm
from physiclaw.core.hardware.grbl import detect_grbl
from physiclaw.core.hardware.solenoid import Solenoid

# Standalone board diagnostics need only pyserial. Load vision on first access.
if TYPE_CHECKING:
    from physiclaw.core.hardware.camera import Camera
    from physiclaw.core.hardware.iphone import AssistiveTouch
else:

    def __getattr__(name: str) -> type:
        if name == "Camera":
            from physiclaw.core.hardware.camera import Camera

            return Camera
        if name == "AssistiveTouch":
            from physiclaw.core.hardware.iphone import AssistiveTouch

            return AssistiveTouch
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StylusArm",
    "Solenoid",
    "Camera",
    "AssistiveTouch",
    "detect_grbl",
]
