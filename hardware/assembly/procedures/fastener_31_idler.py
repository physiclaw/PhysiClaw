"""Render the 20-tooth GT2 idler for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.pulley import Pulley2GT20T


class FA31Idler(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        idler = Pulley2GT20T(kind="idler", toothed=True).build()
        return Compound(label="fastener_31_idler", children=[idler])
