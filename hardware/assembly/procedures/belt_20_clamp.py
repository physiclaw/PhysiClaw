"""Mount the belt clamp on the X-rail slider with four M3 button-head screws.

The clamp's recessed slots face outward (world -Y). Their hole pattern is
centered on the slider, and the screw heads seat on the slot floors. In
the exploded view the slider stays in place while the clamp and screws
move outward and the belt folds open to show the return tails.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.belt_10_motor_a import BE10MotorA
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_BOT_GAP,
    LONG_LENGTH,
    LONG_TOP_GAP,
)
from hardware.assembly.procedures.linear_10_y import RAIL_LENGTH
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.custom.belt_clamp import (
    BeltClamp,
    slot1_center_y,
    slot2_center_y,
    slot_depth,
)
from hardware.parts.custom.belt_clamp import (
    length as clamp_length,
)
from hardware.parts.custom.belt_clamp import (
    thickness as clamp_thickness,
)
from hardware.parts.custom.idler_mount_front import (
    slot_center_y as ld_slot_center_y,
)
from hardware.parts.custom.idler_mount_front import (
    width as ld_block_width,
)
from hardware.parts.custom.idler_mount_motor import length as lu_block_length
from hardware.parts.custom.xy_joint_left import (
    big_csk_y as joint_big_csk_y_n,
)
from hardware.parts.custom.xy_joint_left import (
    csk_hole_from_bottom as joint_csk_hole_from_bottom,
)
from hardware.parts.custom.xy_joint_left import (
    csk_y_spacing as joint_csk_y_spacing,
)
from hardware.parts.custom.xy_joint_left import (
    width as joint_width,
)
from hardware.parts.standard.mgn9h import (
    block_top_z as slider_top_z,
)
from hardware.parts.standard.mgn9h import (
    mount_pitch_x,
    mount_pitch_y,
    slider_position,
)
from hardware.parts.standard.screw import Screw

BHCS_LENGTH = 8  # mm — M3 BHCS underhead length
CLAMP_EXPLODE = 30  # mm — exploded: clamp pulled outboard along world -Y
SCREW_EXPLODE = 30  # mm — exploded: each BHCS shank tip floats this far
#      further outboard than the clamp top face, so
#      the screws read as separate parts that drop
#      into the stadium-slot floors

# Start at the frame's slot face. The Y slider puts the underside of the
# joint one slider height outboard of it. The X rail sits on the beam at
# that depth, so its slider adds a second height toward world -Y.
SLIDER_MOUNT_X = 0
SLIDER_MOUNT_Y = -EXT_THICKNESS - 2 * slider_top_z

# rail_center_z = beam_center_world_z = LEFT-joint big_csk world Z. Walk
# the chain (Y-rail center Z → Y-carriage slider Z → LEFT joint origin Z
# → big_csk world Z) so this file stays in sync with the upstream
# placement math without hardcoded numbers.

_y_rail_center_z = (
    (LONG_LENGTH - LONG_TOP_GAP)
    - lu_block_length / 2
    + (LONG_BOT_GAP - ld_slot_center_y)
    + ld_block_width / 2
) / 2
_y_carriage_slider_z = _y_rail_center_z + (slider_position - 0.5) * RAIL_LENGTH
_joint_grid_y = -joint_width / 2 + joint_csk_hole_from_bottom + joint_csk_y_spacing / 2
_left_joint_origin_z = _y_carriage_slider_z + _joint_grid_y
SLIDER_MOUNT_Z = _left_joint_origin_z - joint_big_csk_y_n


class BE20Clamp(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-9.68, -51.45, -8.14)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base_compound = BE10MotorA(
            exploded=False, illustrate_clamp=self.exploded
        ).build()

        # Belt clamp's M3-hole grid center in its native frame:
        # X = clamp_length / 2 (mirror axis); Y = midpoint of slot1 / slot2.
        clamp_grid_x = clamp_length / 2
        clamp_grid_y = (slot1_center_y + slot2_center_y) / 2

        # Origin: place the clamp's hole-grid center on the slider's mount
        # center, with the bottom face (native -Z, which maps to world +Y
        # under z_dir=(0,-1,0)) flush on the slider top at world Y =
        # SLIDER_MOUNT_Y. Origin Y must therefore be one half-thickness
        # OUTBOARD of the slider top.
        clamp_origin_x = SLIDER_MOUNT_X - clamp_grid_x
        clamp_origin_y = SLIDER_MOUNT_Y - clamp_thickness / 2
        clamp_origin_z = SLIDER_MOUNT_Z - clamp_grid_y
        if self.exploded:
            clamp_origin_y -= CLAMP_EXPLODE

        clamp = BeltClamp().build()
        clamp.move(
            Location(
                Plane(
                    origin=(clamp_origin_x, clamp_origin_y, clamp_origin_z),
                    x_dir=(1, 0, 0),  # native +X (length / mirror axis) → world +X
                    z_dir=(0, -1, 0),  # native +Z (top face)             → world -Y
                )
            )
        )  # → derived native +Y → world +Z

        # 4 × BHCS M3 × 8 — one per stadium-slot round end. Underhead
        # bottoms in the slot floor at world Y = SLIDER_MOUNT_Y -
        # (clamp_thickness - slot_depth); shank threads inboard (world
        # +Y) into the slider's M3 mount hole.
        slot_floor_y = SLIDER_MOUNT_Y - (clamp_thickness - slot_depth)
        if self.exploded:
            screw_underhead_y = slot_floor_y - CLAMP_EXPLODE - SCREW_EXPLODE
        else:
            screw_underhead_y = slot_floor_y

        screws = []
        for hole_dx in (-mount_pitch_x / 2, +mount_pitch_x / 2):
            for hole_dz in (-mount_pitch_y / 2, +mount_pitch_y / 2):
                screw = Screw("BHCS", "M3", BHCS_LENGTH).build()
                screw.move(
                    Location(
                        Plane(
                            origin=(
                                SLIDER_MOUNT_X + hole_dx,
                                screw_underhead_y,
                                SLIDER_MOUNT_Z + hole_dz,
                            ),
                            x_dir=(1, 0, 0),
                            z_dir=(0, -1, 0),  # native +Z (head) → world -Y
                        )
                    )
                )
                screws.append(screw)

        return Compound(
            label="belt_20_clamp",
            children=[
                base_compound,
                clamp,
                *screws,
            ],
        )
