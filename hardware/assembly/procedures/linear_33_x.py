"""Seat the X rail on the slotted face of the 1020 crossbeam.

The rail and beam share a centerline along world X. The rail bottom
rests on the beam's slot face and the slider faces outward (world -Y).
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.linear_31_x import LI31X
from hardware.assembly.procedures.linear_32_x import LI32X
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera

RAIL_EXPLODE = 30  # mm — exploded: rail lifted outward along world -Y


class LI33X(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-1.95, -64.14, -1.85)]
    views = [EXPLODED_CAM1]

    def _build(self) -> Compound:
        base = LI31X(exploded=False)
        base_compound = base.build()

        # Read the 1020's slot-face Y and cross-section center Z from
        # the LI31X hooks so this composition stays free of any
        # frame / joint placement math. Forward joint_base so further
        # downstream consumers (linear_41_idler_lj1) can reach the
        # LI20Joint feature-center hooks without re-deriving placement.
        slot_face_y = base.beam_slot_face_world_y
        rail_center_z = base.beam_center_world_z
        self.joint_base = base.joint_base

        rail_bottom_y = slot_face_y - RAIL_EXPLODE if self.exploded else slot_face_y

        rail = LI32X(exploded=False).build()
        rail.move(
            Location(
                Plane(
                    origin=(0, rail_bottom_y, rail_center_z),
                    x_dir=(1, 0, 0),  # rail native +X (length) → world +X
                    z_dir=(0, -1, 0),  # rail native +Z (top)   → world -Y (outboard)
                )
            )
        )

        return Compound(label="linear_33_x", children=[base_compound, rail])
