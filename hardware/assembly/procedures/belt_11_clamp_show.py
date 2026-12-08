"""Show the bare belt clamp from two angles before mounting it on the X slider."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM0, ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import Camera
from hardware.parts.custom.belt_clamp import BeltClamp


class BE11ClampShow(BaseAssembly):
    camera = [Camera(30.41, -62.04, -162.59), Camera(-16.99, 73.64, 11.14)]
    views = [ASSEMBLED_CAM0, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        clamp = BeltClamp().build()
        return Compound(label="belt_11_clamp_show", children=[clamp])
