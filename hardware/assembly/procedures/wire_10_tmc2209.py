"""Seat two TMC2209 driver modules in the first two driver slots on the MKS DLC32.

Each module rotates a quarter turn about Z so its two rows of eight pins
align with the board headers. The plastic spacers rest on the socket tops.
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
from hardware.parts.standard.tmc2209 import Tmc2209, hdr_plastic_h

SOCKET_TOP = pcb_th + HDR_HEIGHT
MODULE_EXPLODE = 30  # mm from the socket top to the exploded carrier PCB


class WI10Tmc2209(BaseAssembly):
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0, ASSEMBLED_CAM1]

    def __init__(self, *, exploded: bool = False) -> None:
        super().__init__(exploded=exploded)
        # Look over the installed drivers to show the X and Y1 motor sockets.
        self.camera = [ISO, Camera(-21.21, 40.26 if exploded else 64, 7.02)]

    def _build(self) -> Compound:
        board = MksBoard().build()

        # The module origin is on the underside of the carrier PCB.
        carrier_z = SOCKET_TOP + (MODULE_EXPLODE if self.exploded else hdr_plastic_h)
        modules = []
        for dx in DRIVER_X[:2]:
            module = Tmc2209().build()
            module.move(Location((dx, DRIVER_Y, carrier_z), (0, 0, 90)))
            modules.append(module)

        return Compound(label="wire_10_tmc2209", children=[board, *modules])
