"""Render the 2 mm hex key for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.driver import HexDriver


class FA50HexDriver(BaseAssembly):
    camera = [ISO, Camera(127.11, -31.05, 57.85)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        driver = HexDriver(size="2mm").build()
        return Compound(label="fastener_50_hex_driver", children=[driver])
