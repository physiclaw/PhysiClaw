"""Render the M3 square nut for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.nut import Nut


class FA20SquareNut(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        nut = Nut("square", "M3").build()
        return Compound(label="fastener_20_square_nut", children=[nut])
