"""Mount motor B on the right pair of T-nuts in the short motor-end extrusion.

The spacers sit against the slot face and the cable connector faces
outward. The mounted bracket and shaft define the plane used later to
position the drive pulley and align its set screw with the shaft flat.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_LENGTH,
    SHORT_LENGTH,
    SHORT_TOP_END_GAP,
    SHORT_TOP_INNER_GAP,
)
from hardware.assembly.procedures.motor_11_frame import MO11Frame
from hardware.assembly.procedures.motor_20_bracket import MO20Bracket
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.standard.extrusion import cb_end_offset

MOTOR_EXPLODE = 40  # mm — exploded: outboard air gap, slot face → bracket bottom


class MO21Frame(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-41.17, 59.81, -134.40)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Base layer — always assembled. Bundles frame + all 4 idler
        # corner mounts + their brackets + left motor; this step adds
        # the right motor + bracket on top. Keep the base instance so
        # downstream consumers (motor_30_pulley) can read its
        # ``pulley_plane`` for the left motor.
        self.base = MO11Frame(exploded=False)
        base_compound = self.base.build()

        # Target t-nuts: short_top's RIGHT TWO standard M5 t-nuts.
        # Mirror of motor_11_frame's left pair across the world YZ
        # plane.
        right_t1_world_x = SHORT_LENGTH / 2 - SHORT_TOP_END_GAP - SHORT_TOP_INNER_GAP
        right_t2_world_x = SHORT_LENGTH / 2 - SHORT_TOP_END_GAP
        short_top_world_z = LONG_LENGTH - cb_end_offset

        # See motor_11_frame for the hook-based placement derivation —
        # the math is mirror-identical, only origin_x flips sign.
        bracket_asm = MO20Bracket(exploded=False)
        motor_compound = bracket_asm.build()

        origin_x = (right_t1_world_x + right_t2_world_x) / 2
        origin_y = (
            -EXT_THICKNESS - bracket_asm.stack_height + bracket_asm.bracket_bottom_z
        )
        if self.exploded:
            origin_y -= MOTOR_EXPLODE
        origin_z = short_top_world_z - bracket_asm.m5_native_x

        motor_compound.move(
            Location(
                Plane(
                    origin=(origin_x, origin_y, origin_z),
                    x_dir=(
                        0,
                        0,
                        +1,
                    ),  # native +X (bracket length) → world +Z (into frame)
                    z_dir=(0, -1, 0),  # native +Z (bracket / head side) → world -Y
                )
            )
        )  # → native +Y (M5 pair) → world -X (along short_top)

        # Mirror of MO11Frame.pulley_plane for the right motor.
        # MO20Bracket leaves the motor un-rotated so the D-flat is on
        # the motor's native +Y → world -X here; pick x_dir so the
        # pulley's native +Y set-screw points world -X.
        self.pulley_plane = Plane(
            origin=(origin_x, origin_y - bracket_asm.bracket_top_z, origin_z),
            x_dir=(0, 0, +1),
            z_dir=(0, -1, 0),
        )

        return Compound(
            label="motor_21_frame",
            children=[
                base_compound,
                motor_compound,
            ],
        )
