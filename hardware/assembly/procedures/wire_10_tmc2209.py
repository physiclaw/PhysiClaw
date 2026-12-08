"""Seat two TMC2209 driver modules in the first two sockets on the MKS DLC32.

Each module rotates a quarter turn about Z so its two rows of eight pins
align with the board headers. Its mount plane rests on the socket tops.
"""

from build123d import Compound, Location

from hardware.assembly.base import (
    ASSEMBLED_CAM0,
    ASSEMBLED_CAM1,
    EXPLODED_CAM1,
    BaseAssembly,
)
from hardware.assembly.projection import ISO, Camera
from hardware.parts.standard.board import (
    DRIVER_X,
    DRIVER_Y,
    HDR_HEIGHT,
    MksBoard,
    pcb_th,
)
from hardware.parts.standard.tmc2209 import Tmc2209

SOCKET_TOP = pcb_th + HDR_HEIGHT  # driver-socket top (carrier bottom seats here)
MODULE_EXPLODE = 30  # mm — exploded: modules lifted off their slots along +Z


class WI10Tmc2209(BaseAssembly):
    camera = [ISO, Camera(-21.21, 40.26, 7.02)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        board = MksBoard().build()

        modules = []
        for dx in DRIVER_X[:2]:  # two modules, in the first two driver slots
            # +90° about Z aligns the module's 2×8 pins with the slot's two
            # 1×8 sockets; carrier bottom seats on the socket tops.
            module = Tmc2209().build()
            mz = SOCKET_TOP + (MODULE_EXPLODE if self.exploded else 0)
            module.move(Location((dx, DRIVER_Y, mz), (0, 0, 90)))
            modules.append(module)

        return Compound(label="wire_10_tmc2209", children=[board, *modules])
