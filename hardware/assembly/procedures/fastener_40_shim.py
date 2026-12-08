"""Render the 0.5 mm M5 shim washer for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.ring import Ring


class FA40Shim(BaseAssembly):
    camera = [ISO, Camera(96.55, 39.21, -120.96)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        shim = Ring("M5x8x0.5").build()
        return Compound(label="fastener_40_shim", children=[shim])
