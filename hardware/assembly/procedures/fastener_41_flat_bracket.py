"""Render the two-hole flat mounting bracket for the manual's hardware reference."""

from build123d import Compound

from hardware.assembly.base import ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.bracket import FlatBracket


class FA41FlatBracket(BaseAssembly):
    camera = [ISO, Camera(32.55, -65.32, -172.53)]
    views = [ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        bracket = FlatBracket().build()
        return Compound(label="fastener_41_flat_bracket", children=[bracket])
