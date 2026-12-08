"""Render the smooth idler for the back of the GT2 belt for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.pulley import Pulley2GT20T


class FA32IdlerSmooth(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        idler = Pulley2GT20T(kind="idler", toothed=False).build()
        return Compound(label="fastener_32_idler_smooth", children=[idler])
