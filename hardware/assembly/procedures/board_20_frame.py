"""Seat the PCB holder on the outward face of the short motor-end extrusion.

A quarter turn about Z places one hammer T-nut in each slot, with the
standoffs facing world +Z. The PCB uses the same placement in the next step.
"""

from build123d import Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.procedures.board_10_holder_tnut import BO10HolderTnut
from hardware.assembly.procedures.frame_10_extrusion_tnut import LONG_LENGTH
from hardware.assembly.procedures.phone_40_bed_frame import PH40BedFrame
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.custom.pcb_holder import rib_cx, tab_thick

SHORT_FACE_Z = LONG_LENGTH  # mm — top short 2040 outward (+Z) side face
HOLDER_X = 0  # mm — position along the short (centered)
EXPLODE = 60  # mm — exploded: holder pulled out along +Z off the face

# board_10 (holder native frame) → mounted on the top short's +Z side face.
# +90° about Z aligns the rib's two nuts across the two Y=±10 slots; the
# translation seats the rib face on Z = SHORT_FACE_Z and centers the nuts on
# Y = 0. Exposed so board_30 can place the PCB with the same transform.
BOARD_PLACEMENT = Location((HOLDER_X, -rib_cx, SHORT_FACE_Z + tab_thick), (0, 0, 90))


class BO20Frame(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(39.94, 62.62, 133.88)]
    views = [ASSEMBLED_CAM0, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        base = PH40BedFrame(exploded=False).build()

        board = BO10HolderTnut(exploded=False).build()
        board.move(BOARD_PLACEMENT)
        if self.exploded:
            board.move(Location((0, 0, EXPLODE)))

        return Compound(label="board_20_frame", children=[base, board])
