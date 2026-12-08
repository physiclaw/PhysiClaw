"""Seat the tube holder beside the PCB holder on the short motor-end extrusion.

The holder sits on the -X side. A half turn about Z points its socket
toward world -Y and aligns its two hammer T-nuts with the frame slots.
"""

from build123d import MM, Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.procedures.board_20_frame import SHORT_FACE_Z
from hardware.assembly.procedures.board_30_pcb import BO30Pcb
from hardware.assembly.procedures.board_31_tube_tnut import BO31TubeTnut
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.custom import tube_holder as TH

TH_X = (
    -65 * MM
)  # position along the extrusion (-X side; socket boss points world -Y = up)
EXPLODE = 60  # mm — exploded: holder sub-assembly lifted off along +Z

# board_31 sub-assembly (TubeHolder native frame) → mounted on the top short 2040's
# +Z side face. 180° about Z points the socket boss along world -Y (physically up),
# so the spigot stands up; the translation seats the rib face on Z = SHORT_FACE_Z.
# Exposed so board_40_teflon routes the tube from the same placement.
TUBE_HOLDER_PLACEMENT = Location((TH_X, 0, SHORT_FACE_Z + TH.tab_thick), (0, 0, 180))


class BO32TubeHolder(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-53.22, 43.33, -109.69)]
    views = [ASSEMBLED_CAM0, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        base = BO30Pcb(exploded=False).build()

        sub = BO31TubeTnut(exploded=False).build()
        sub.move(TUBE_HOLDER_PLACEMENT)
        if self.exploded:
            sub.move(Location((0, 0, EXPLODE)))

        return Compound(label="board_32_tube_holder", children=[base, sub])
