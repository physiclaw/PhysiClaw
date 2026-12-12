"""Mount a Y rail on each long frame member between its two idler blocks.

The blocks occupy different lengths at the two ends. Centering each rail
in the remaining space keeps it clear of both blocks. The slot faces set
the mounting depth and both rail sliders face outward.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_BOT_GAP,
    LONG_LENGTH,
    LONG_TOP_GAP,
    SHORT_LENGTH,
)
from hardware.assembly.procedures.linear_10_y import LI10Y
from hardware.assembly.procedures.motor_30_pulley import MO30Pulley
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.custom.idler_mount_front import (
    slot_center_y as ld_slot_center_y,
)
from hardware.parts.custom.idler_mount_front import (
    width as ld_block_width,
)
from hardware.parts.custom.idler_mount_motor import length as lu_block_length
from hardware.parts.standard.mgn9h import (
    block_top_z as slider_top_z,
)

RAIL_EXPLODE = 40  # mm — exploded: outboard air gap, slot face → rail bottom

# Center each rail between the facing edges of the two idler blocks.
# The front block mounts through an offset slot. The motor-side block
# is centered on its T-nut.
_FRONT_BLOCK_TOP_Z = LONG_BOT_GAP - ld_slot_center_y + ld_block_width / 2
_MOTOR_BLOCK_BOTTOM_Z = LONG_LENGTH - LONG_TOP_GAP - lu_block_length / 2
RAIL_CENTER_Z = (_FRONT_BLOCK_TOP_Z + _MOTOR_BLOCK_BOTTOM_Z) / 2
SLIDER_CENTER_Z = RAIL_CENTER_Z + (LI10Y.slider_position - 0.5) * LI10Y.rail_length


class LI11Y(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-57.02, 34.80, -114.34)]
    views = [EXPLODED_CAM1]

    def _build(self) -> Compound:
        # Base layer — always assembled.
        base_compound = MO30Pulley(exploded=False).build()

        half_w = SHORT_LENGTH / 2 + EXT_THICKNESS / 2
        slot_face_y = -EXT_THICKNESS

        rail_bottom_y = slot_face_y - RAIL_EXPLODE if self.exploded else slot_face_y

        rails = []
        # World centers of the two M3 mount-hole grids, left slider first.
        self.slider_mount_centers: list[tuple[float, float, float]] = []
        for world_x in (-half_w, +half_w):
            rail_compound = LI10Y(exploded=False).build()
            rail_compound.move(
                Location(
                    Plane(
                        origin=(world_x, rail_bottom_y, RAIL_CENTER_Z),
                        x_dir=(0, 0, +1),  # rail native +X (length) → world +Z
                        z_dir=(0, -1, 0),  # rail native +Z (top)    → world -Y
                    )
                )
            )
            rails.append(rail_compound)
            self.slider_mount_centers.append(
                (world_x, rail_bottom_y - slider_top_z, SLIDER_CENTER_Z)
            )

        return Compound(label="linear_11_y", children=[base_compound, *rails])
