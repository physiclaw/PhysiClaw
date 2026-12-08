"""Render the M3 hex nut for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.nut import Nut


class FA21HexNut(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        nut = Nut("hex", "M3").build()
        return Compound(label="fastener_21_hex_nut", children=[nut])
