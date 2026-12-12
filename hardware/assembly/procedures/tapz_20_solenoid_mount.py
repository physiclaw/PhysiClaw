"""Attach the solenoid and its mount to the belt clamp on the X carriage.

The mount moves as one subassembly. Its plate seats on top of the clamp
and its wall wraps over the front face. Four button-head screws through
the plate engage square nuts in the horizontal pockets. Two countersunk
screws through the wall engage nuts in the vertical pockets.

In the exploded view the assembly lifts along world -Y, the wall screws
also withdraw along -Z, and the nuts slide out to either side along X.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.belt_routing import (
    CLAMP_ORIGIN_Y,
    CLAMP_ORIGIN_Z,
    SLIDER_MOUNT_X,
    SLIDER_MOUNT_Y,
)
from hardware.assembly.procedures import tapz_11_solenoid_attach as attachment
from hardware.assembly.procedures.belt_30_motor_b import BE30MotorB
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts._fits import M3_NUT_T
from hardware.parts.custom import belt_clamp as clamp
from hardware.parts.custom import solenoid_mount as mount
from hardware.parts.standard.nut import SPECS as NUT_SPECS
from hardware.parts.standard.nut import Nut
from hardware.parts.standard.screw import FHCS_DIMS, Screw, head_skirt

BHCS_LENGTH = 8  # mm from the underside of the head to the tip
FHCS_LENGTH = 10  # mm including the countersunk head
EXPLODE_OUT = 30  # mm along world -Y
SCREW_EXPLODE = 30  # mm between the displaced plate and screw head
FHCS_EXPLODE = 30  # mm along world -Z
NUT_EXPLODE = 15  # mm outward along world X

NUT_THICKNESS = NUT_SPECS["square"]["M3"]["thickness"]
FHCS_HEAD_HEIGHT = FHCS_DIMS["M3"]["k"] + head_skirt  # cone + rim skirt

# The installed clamp maps local +Y to world +Z and local +Z to world -Y.
CLAMP_TOP_Y = CLAMP_ORIGIN_Y - clamp.thickness / 2
_hole_dx = clamp.length - clamp.corner_hole_offset
_hole_dz = clamp.width / 2 - clamp.corner_hole_offset
CORNER_HOLE_X = [SLIDER_MOUNT_X - _hole_dx, SLIDER_MOUNT_X + _hole_dx]
CORNER_HOLE_Z = [CLAMP_ORIGIN_Z - _hole_dz, CLAMP_ORIGIN_Z + _hole_dz]

# The nuts sit halfway into their pockets from the top and front faces.
HNUT_Y = CLAMP_TOP_Y + clamp.left_rect1_top_offset + M3_NUT_T / 2
VNUT_Y = SLIDER_MOUNT_Y - clamp.front_hole_offset
VNUT_Z = (
    CLAMP_ORIGIN_Z - clamp.width / 2 + clamp.left_rect2_right_from_front + M3_NUT_T / 2
)

# The mount's local +Z face rests on the clamp. Its local +Y axis points
# along world -Z, so add the hole-grid offset to align the two grids.
MOUNT_ORIGIN_X = SLIDER_MOUNT_X
MOUNT_ORIGIN_Y = CLAMP_TOP_Y - mount.thickness / 2
MOUNT_ORIGIN_Z = CLAMP_ORIGIN_Z + mount.keyboard_rect_center_y

# ── tapz_11-world → tapz_20-world transform ───────────────────────────────────
# Rotate (x, y, z) to (y, -z, -x), then translate the rotated mount origin
# to its position on the clamp.
TAPZ11_TO_TAPZ20 = Location(
    Plane(
        origin=(
            MOUNT_ORIGIN_X - attachment.MOUNT_ORIGIN_Y,
            MOUNT_ORIGIN_Y + attachment.MOUNT_ORIGIN_Z,
            MOUNT_ORIGIN_Z + attachment.MOUNT_ORIGIN_X,
        ),
        x_dir=(0, 0, -1),
        z_dir=(0, -1, 0),
    )
)


class TZ20SolenoidMount(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-13.83, -31.54, -31.35)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base_compound = BE30MotorB(exploded=False).build()

        # Keep the solenoid, tip and mount together in both views.
        sub = attachment.TZ11SolenoidAttach(exploded=False).build()
        sub.move(TAPZ11_TO_TAPZ20)
        if self.exploded:
            sub.move(Location((0, -EXPLODE_OUT, 0)))

        # The button heads seat on the exposed face of the plate.
        bhcs_underhead_y = CLAMP_TOP_Y - mount.thickness
        if self.exploded:
            bhcs_underhead_y -= EXPLODE_OUT + SCREW_EXPLODE

        bhcs_screws = []
        for world_x in CORNER_HOLE_X:
            for world_z in CORNER_HOLE_Z:
                screw = Screw("BHCS", "M3", BHCS_LENGTH).build()
                screw.move(
                    Location(
                        Plane(
                            origin=(world_x, bhcs_underhead_y, world_z),
                            x_dir=(1, 0, 0),
                            z_dir=(0, -1, 0),  # native +Z (head) → world -Y
                        )
                    )
                )
                bhcs_screws.append(screw)

        # The horizontal nuts slide in from either side along X. Their
        # flat faces point toward the plate screws at world -Y.
        nut_xs = CORNER_HOLE_X
        if self.exploded:
            left, right = CORNER_HOLE_X
            nut_xs = [left - NUT_EXPLODE, right + NUT_EXPLODE]
        horizontal_nuts = []
        for nut_x in nut_xs:
            for world_z in CORNER_HOLE_Z:
                nut = Nut("square", "M3").build()
                nut.move(
                    Location(
                        Plane(
                            origin=(nut_x, HNUT_Y - NUT_THICKNESS / 2, world_z),
                            x_dir=(1, 0, 0),
                            z_dir=(0, 1, 0),
                        )
                    )
                )
                horizontal_nuts.append(nut)

        # The wall screws point along world +Z. Offset each screw origin
        # by the full head height so the head sits flush with the back wall.
        wall_back_z = MOUNT_ORIGIN_Z - mount.width / 2
        csk_native_z = mount.thickness / 2 + mount.screen_corner_csk_hole_from_bottom
        csk_world_y = MOUNT_ORIGIN_Y + csk_native_z
        fhcs_under_z = wall_back_z + FHCS_HEAD_HEIGHT
        if self.exploded:
            csk_world_y -= EXPLODE_OUT
            fhcs_under_z -= FHCS_EXPLODE

        fhcs_screws = []
        for world_x in CORNER_HOLE_X:
            screw = Screw("FHCS", "M3", FHCS_LENGTH).build()
            screw.move(
                Location(
                    Plane(
                        origin=(world_x, csk_world_y, fhcs_under_z),
                        x_dir=(1, 0, 0),
                        z_dir=(0, 0, -1),
                    )
                )
            )
            fhcs_screws.append(screw)

        # The vertical nuts face the wall screws at world -Z.
        vertical_nuts = []
        for nut_x in nut_xs:
            nut = Nut("square", "M3").build()
            nut.move(
                Location(
                    Plane(
                        origin=(nut_x, VNUT_Y, VNUT_Z - NUT_THICKNESS / 2),
                        x_dir=(1, 0, 0),
                        z_dir=(0, 0, 1),
                    )
                )
            )
            vertical_nuts.append(nut)

        return Compound(
            label="tapz_20_solenoid_mount",
            children=[
                base_compound,
                sub,
                *bhcs_screws,
                *horizontal_nuts,
                *fhcs_screws,
                *vertical_nuts,
            ],
        )
