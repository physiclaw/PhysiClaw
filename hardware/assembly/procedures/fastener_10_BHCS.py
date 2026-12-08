"""Render the M3 button-head cap screw (BHCS) for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.screw import Screw


class FA10BHCS(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        screw = Screw("BHCS", "M3", 8).build()
        return Compound(label="fastener_10_BHCS", children=[screw])
