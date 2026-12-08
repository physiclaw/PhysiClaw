"""Render the M5 slide-in T-nut for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.t_nut import TNut


class FA22TNutStandard(BaseAssembly):
    camera = [ISO, Camera(-146.86, -20.29, 53.79)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        tnut = TNut("standard", "M5").build()
        return Compound(label="fastener_22_tnut_standard", children=[tnut])
