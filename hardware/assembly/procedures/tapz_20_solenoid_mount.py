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
from hardware.assembly.procedures.belt_20_clamp import (
    SLIDER_MOUNT_X,
    SLIDER_MOUNT_Y,
    SLIDER_MOUNT_Z,
)
from hardware.assembly.procedures.belt_30_motor_b import BE30MotorB
from hardware.assembly.procedures.tapz_11_solenoid_attach import (
    MOUNT_ORIGIN_X as _TZ11_MOUNT_X,
)
from hardware.assembly.procedures.tapz_11_solenoid_attach import (
    MOUNT_ORIGIN_Y as _TZ11_MOUNT_Y,
)
from hardware.assembly.procedures.tapz_11_solenoid_attach import (
    MOUNT_ORIGIN_Z as _TZ11_MOUNT_Z,
)
from hardware.assembly.procedures.tapz_11_solenoid_attach import (
    TZ11SolenoidAttach,
)
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts._fits import M3_NUT_T
from hardware.parts.custom.belt_clamp import (
    corner_hole_offset,
    front_hole_offset,
    left_rect1_top_offset,
    left_rect2_right_from_front,
    slot1_center_y,
    slot2_center_y,
)
from hardware.parts.custom.belt_clamp import (
    length as clamp_length,
)
from hardware.parts.custom.belt_clamp import (
    thickness as clamp_thickness,
)
from hardware.parts.custom.belt_clamp import (
    width as clamp_width,
)
from hardware.parts.custom.solenoid_mount import (
    keyboard_rect_center_y as mount_keyboard_center_y,
)
from hardware.parts.custom.solenoid_mount import (
    screen_corner_csk_hole_from_bottom,
)
from hardware.parts.custom.solenoid_mount import (
    thickness as mount_plate_thickness,
)
from hardware.parts.custom.solenoid_mount import (
    width as mount_width,
)
from hardware.parts.standard.nut import SPECS as NUT_SPECS
from hardware.parts.standard.nut import Nut
from hardware.parts.standard.screw import FHCS_DIMS, Screw, head_skirt

BHCS_LENGTH = 8  # mm — M3 BHCS underhead length (plate corner → clamp top corner)
FHCS_LENGTH = 10  # mm — M3 FHCS overall length (wall corner CSK)
EXPLODE_OUT = 30  # mm — exploded: TZ11SolenoidAttach lifted outboard along world -Y
SCREW_EXPLODE = 30  # mm — exploded: BHCS shank tip floats further along world -Y
FHCS_EXPLODE = 30  # mm — exploded: FHCS lifted out of its CSK along world -Z
NUT_EXPLODE = 15  # mm — exploded: each nut pulled out its install axis by this much

NUT_THICKNESS = NUT_SPECS["square"]["M3"]["thickness"]
FHCS_HEAD_HEIGHT = FHCS_DIMS["M3"]["k"] + head_skirt  # cone + rim skirt

# ── BeltClamp feature positions in tapz_20 world ─────────────────────────────
# Clamp placement (BE20Clamp): origin = (-length/2, SLIDER_MOUNT_Y - thickness/2,
# SLIDER_MOUNT_Z - clamp_grid_y), x_dir = (1,0,0), z_dir = (0,-1,0). So clamp
# native +X → world +X, +Y → world +Z, +Z → world -Y.
_clamp_origin_x = SLIDER_MOUNT_X - clamp_length / 2
_clamp_grid_y = (slot1_center_y + slot2_center_y) / 2
_clamp_origin_y = SLIDER_MOUNT_Y - clamp_thickness / 2
_clamp_origin_z = SLIDER_MOUNT_Z - _clamp_grid_y


# The plate's native +Z face seats against the top of the clamp.
CLAMP_TOP_Y = (
    _clamp_origin_y - clamp_thickness / 2
)  # = SLIDER_MOUNT_Y - clamp_thickness
# Clamp top corner-hole X positions: pre-mirror hole at native X =
# -length/2 + corner_hole_offset (= -6); mirror about x = length/2 puts
# its copy at native X = 3·length/2 - corner_hole_offset (= +26). With
# _clamp_origin_x = -length/2, world X = ±(length - corner_hole_offset)
# = ±16.
_CORNER_NX_LEFT = -clamp_length / 2 + corner_hole_offset
_CORNER_NX_RIGHT = +3 * clamp_length / 2 - corner_hole_offset
CORNER_HOLE_X = [_clamp_origin_x + nx for nx in (_CORNER_NX_LEFT, _CORNER_NX_RIGHT)]

# Clamp top corner-hole Y rows (in clamp native Y, mapped to world Z).
_CORNER_NY_NEG = -clamp_width / 2 + corner_hole_offset  # -Y corner (= -8.5)
_CORNER_NY_POS = +clamp_width / 2 - corner_hole_offset  # +Y corner (= +8.5)
CORNER_HOLE_Z = [_clamp_origin_z + ny for ny in (_CORNER_NY_NEG, _CORNER_NY_POS)]

# Horizontal-pocket nut center, in clamp native Z.
# Slot top is at face_local Y = clamp_thickness - left_rect1_top_offset; the
# nut socket rectangle has height M3_NUT_T (= face-local Y), so its center is
# half that below the top.
_HNUT_NZ = -clamp_thickness / 2 + (
    clamp_thickness - left_rect1_top_offset - M3_NUT_T / 2
)
HNUT_Y = _clamp_origin_y - _HNUT_NZ
# Horizontal nut Y in native Y matches the corner-hole Y row (centered on the
# screw axis at native Y = ±8.5).

# Vertical-pocket nut center, in clamp native (Y, Z).
# Face-local X = clamp_width - left_rect2_right_from_front - left_rect2_w/2,
# where left_rect2_w = M3_NUT_T. Face-local Y = front_hole_offset.
_VNUT_NY = +clamp_width / 2 - (clamp_width - left_rect2_right_from_front - M3_NUT_T / 2)
_VNUT_NZ = -clamp_thickness / 2 + front_hole_offset
VNUT_Y = _clamp_origin_y - _VNUT_NZ
VNUT_Z = _clamp_origin_z + _VNUT_NY

# ── SolenoidMount placement in tapz_20 world ──────────────────────────────────
# The plate's native +Z face seats on CLAMP_TOP_Y. Its hole-grid center
# must line up with the clamp grid at _clamp_origin_z. Native +Y points
# toward world -Z, so add the native grid offset to get the mount origin.
MOUNT_ORIGIN_X = SLIDER_MOUNT_X
MOUNT_ORIGIN_Y = CLAMP_TOP_Y - mount_plate_thickness / 2
MOUNT_ORIGIN_Z = _clamp_origin_z + mount_keyboard_center_y

# ── tapz_11-world → tapz_20-world transform ───────────────────────────────────
# Move the whole tapz_11 assembly using the mount as the reference part.
# The rotation maps (x, y, z) in the old frame to (y, -z, -x) here.
# Subtract the rotated old mount origin from the target mount origin
# to get the translation.
TAPZ11_TO_TAPZ20 = Location(
    Plane(
        origin=(
            MOUNT_ORIGIN_X - _TZ11_MOUNT_Y,
            MOUNT_ORIGIN_Y + _TZ11_MOUNT_Z,
            MOUNT_ORIGIN_Z + _TZ11_MOUNT_X,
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

        # SolenoidMount + solenoid + tip + wall BHCS — pulled in as a rigid
        # sub-assembly, then optionally lifted outboard along world -Y.
        sub = TZ11SolenoidAttach(exploded=False).build()
        sub.move(TAPZ11_TO_TAPZ20)
        if self.exploded:
            sub.move(Location((0, -EXPLODE_OUT, 0)))

        # ── 4 × BHCS M3 × 8 — plate corners → clamp top corner holes ──────────
        # Screw native +Z (head direction) → world -Y so the head sits on the
        # plate's exposed (outboard) face. Underhead seating plane lands at
        # the plate's exposed face Y; in exploded mode the screw moves with
        # the sub-assembly and floats SCREW_EXPLODE further outboard.
        plate_exposed_y = CLAMP_TOP_Y - mount_plate_thickness
        if self.exploded:
            bhcs_underhead_y = plate_exposed_y - EXPLODE_OUT - SCREW_EXPLODE
        else:
            bhcs_underhead_y = plate_exposed_y

        bhcs_screws = []
        for world_x in CORNER_HOLE_X:
            for world_z in CORNER_HOLE_Z:
                screw = Screw("BHCS", "M3", BHCS_LENGTH).build()
                screw.move(
                    Location(
                        Plane(
                            origin=(world_x, bhcs_underhead_y, world_z),
                            x_dir=(1, 0, 0),  # round screw — choice cosmetic
                            z_dir=(0, -1, 0),  # native +Z (head) → world -Y
                        )
                    )
                )
                bhcs_screws.append(screw)

        # ── 4 × M3 square nuts — captive in the BeltClamp horizontal pockets ──
        # Bore along world Y direction (matches BHCS axis). The flat
        # (unchamfered) face is presented to the screw thread (world -Y, the
        # BHCS entrance side), so nut native -Z faces world -Y, i.e. native +Z
        # → world +Y. Each nut slides into its slot from world ±X (the LEFT
        # / RIGHT face of the clamp). Exploded: pull out along that axis by
        # NUT_EXPLODE.
        horizontal_nuts = []
        for world_x in CORNER_HOLE_X:
            install_dir = -1 if world_x < 0 else +1  # -X face for LEFT, +X for RIGHT
            nut_x = world_x + (install_dir * NUT_EXPLODE if self.exploded else 0)
            for world_z in CORNER_HOLE_Z:
                nut = Nut("square", "M3").build()
                nut.move(
                    Location(
                        Plane(
                            origin=(nut_x, HNUT_Y - NUT_THICKNESS / 2, world_z),
                            x_dir=(1, 0, 0),
                            z_dir=(
                                0,
                                +1,
                                0,
                            ),  # nut native +Z (chamfer) → world +Y (away from screw)
                        )
                    )
                )
                horizontal_nuts.append(nut)

        # ── 2 × FHCS M3 × 10 — heads sunk in the wall corner CSK holes ────────
        # The CSK pair sits screen_corner_csk_hole_from_bottom (= 12 mm) up
        # the wall (mount native Z = thickness/2 + 12 = +13) and 4 mm in from
        # each plate end. With native +Z → world +Y, the CSK pair lands at
        # world Y = MOUNT_ORIGIN_Y + 13 = CLAMP_TOP_Y + 12 — exactly the
        # clamp's front-face hole Y. The screw axis runs along world Z; the
        # head's wide top sits FLUSH with the wall BACK face (world Z =
        # MOUNT_ORIGIN_Z - mount_width/2) and the cone sinks into the CSK
        # toward world +Z. The shank exits the screen face and threads into
        # the clamp front-face hole, engaging the captive square nut in the
        # vertical pocket. Underhead seating plane = back face + head height
        # so the head ends up FLUSH (not standing proud of the surface).
        wall_back_z = MOUNT_ORIGIN_Z - mount_width / 2
        csk_native_z = mount_plate_thickness / 2 + screen_corner_csk_hole_from_bottom
        csk_world_y = MOUNT_ORIGIN_Y + csk_native_z
        fhcs_under_z = wall_back_z + FHCS_HEAD_HEIGHT
        if self.exploded:
            csk_world_y -= EXPLODE_OUT  # travel with sub-assembly along world -Y
            fhcs_under_z -= FHCS_EXPLODE  # plus lift out of the CSK along world -Z

        fhcs_screws = []
        for world_x in CORNER_HOLE_X:
            screw = Screw("FHCS", "M3", FHCS_LENGTH).build()
            screw.move(
                Location(
                    Plane(
                        origin=(world_x, csk_world_y, fhcs_under_z),
                        x_dir=(1, 0, 0),
                        z_dir=(
                            0,
                            0,
                            -1,
                        ),  # native +Z (head) → world -Z (head sinks into CSK from back face)
                    )
                )
            )
            fhcs_screws.append(screw)

        # ── 2 × M3 square nuts — captive in the BeltClamp vertical pockets ────
        # Bore along world Z direction (matches the clamp's front-face hole
        # axis). The flat (unchamfered) face is presented to the screw thread
        # (world -Z, where the FHCS approaches from through the wall), so nut
        # native -Z faces world -Z, i.e. native +Z → world +Z. Each nut slides
        # into its slot from world ±X (LEFT / RIGHT face). Exploded: pull
        # along that axis.
        vertical_nuts = []
        for world_x in CORNER_HOLE_X:
            install_dir = -1 if world_x < 0 else +1
            nut_x = world_x + (install_dir * NUT_EXPLODE if self.exploded else 0)
            nut = Nut("square", "M3").build()
            nut.move(
                Location(
                    Plane(
                        origin=(nut_x, VNUT_Y, VNUT_Z - NUT_THICKNESS / 2),
                        x_dir=(1, 0, 0),
                        z_dir=(
                            0,
                            0,
                            +1,
                        ),  # nut native +Z (chamfer) → world +Z (away from screw)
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
