"""Render the M5 hammer T-nut for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.t_nut import TNut


class FA23TNutHammer(BaseAssembly):
    camera = [ISO, Camera(167.79, -34.56, -36.49)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        tnut = TNut("hammer", "M5").build()
        return Compound(label="fastener_23_tnut_hammer", children=[tnut])
