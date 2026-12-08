"""Render the M3 countersunk flat-head cap screw (FHCS) for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.screw import Screw


class FA12FHCS(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        screw = Screw("FHCS", "M3", 8).build()
        return Compound(label="fastener_12_FHCS", children=[screw])
