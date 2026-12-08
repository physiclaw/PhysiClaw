"""Render the M3 socket-head cap screw (SHCS) for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.screw import Screw


class FA11SHCS(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        screw = Screw("SHCS", "M3", 10).build()
        return Compound(label="fastener_11_SHCS", children=[screw])
