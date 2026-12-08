"""Fit the mounting plate and spacers to the left NEMA 17 motor (motor A).

Four M3 screws secure the plate around the shaft. Two M5 screws pass
through the offset end of the plate and its spacers to engage preloaded
T-nuts when the motor is mounted on the frame. The spacers set the motor
standoff for the lower belt plane.
"""

from build123d import Axis, Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM1, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.projection import FRONT_LEFT_HIGH, Camera
from hardware.parts.standard.bracket import (
    MotorBracket as MotorBracketPart,
)
from hardware.parts.standard.bracket import (
    motor_m5_pitch,
    motor_m5_x_inset,
    motor_mount_pitch,
    motor_plate_length,
    motor_plate_thick,
    motor_shaft_x_offset,
)
from hardware.parts.standard.motor import Nema17Motor, default_height
from hardware.parts.standard.ring import SPECS as RING_SPECS
from hardware.parts.standard.ring import Ring
from hardware.parts.standard.screw import Screw

BHCS_M3_LENGTH = 6  # mm — BHCS M3 underhead length (motor mount)
BRACKET_GAP = 30  # mm — exploded: motor top face → bracket bottom
SCREW_GAP = 15  # mm — exploded: bracket top → screw shank tip
RING_GAP = 12  # mm — exploded: bracket bottom → ring top (drop
#      the rings clear of the bracket so the
#      spacer reads as a separate part)
RING_STACK_GAP = 6  # mm — exploded: gap between stacked spacers on one
#      M5 hole so each reads as a distinct part


class MO10Bracket(BaseAssembly):
    # compound_label identifies the assembly in the CAD tree. Exported
    # filenames use the subclass's module name.
    compound_label: str = "motor_10_bracket"
    # Frame-mount spacer + matching M5 screw length. Motor A (this class)
    # stands off an 8 mm spacer so its pulley lands on the LOWER belt plane;
    # Motor B (motor_20_bracket) overrides to a 12 mm spacer (M6x12x12, UPPER
    # plane) and the longer M5×20 screw that spans it.
    RING_SPEC: str = "M6x12x8"  # 12 mm OD × 8 mm tall spacer (M6 bore)
    RING_COUNT: int = 1  # spacers stacked per M5 hole (standoff = N × ring)
    BHCS_M5_LENGTH: int = 16  # mm — BHCS M5 underhead length (frame mount)
    motor_z_rotation: float = 180  # 180° puts the plug on native +Y → world
    # -X (LEFT side from top view) when
    # placed via motor_11_frame's mapping.
    camera = [FRONT_LEFT_HIGH, Camera(-155.66, 16.36, 1.12)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        motor = Nema17Motor().build().rotate(Axis.Z, self.motor_z_rotation)
        bracket = MotorBracketPart().build()
        screws_m3 = [Screw("BHCS", "M3", BHCS_M3_LENGTH).build() for _ in range(4)]
        screws_m5 = [Screw("BHCS", "M5", self.BHCS_M5_LENGTH).build() for _ in range(2)]
        ring_height = RING_SPECS[self.RING_SPEC]["height"]
        stack_height = ring_height * self.RING_COUNT

        # Motor: centered at origin; body top face at z = +height/2.
        # M3 threaded mounts sit at world (±half_pitch, ±half_pitch,
        # motor_top_z), 4 mm deep into the body.
        motor_top_z = default_height / 2

        # Bracket translation: the shaft hole sits at bracket-local
        # x = -plate_length/2 + shaft_offset (= -10). Shift the bracket
        # by the negative of that so the shaft hole lands at world
        # (0, 0) — directly over the motor shaft. The four bracket M3
        # holes (bracket-local at the shaft hole ± mount_pitch/2) then
        # land at world (±half_pitch, ±half_pitch), over the motor's
        # mounts. The two M5 holes land at world (m5_world_x, ±half_m5).
        bracket_dx = motor_plate_length / 2 - motor_shaft_x_offset
        half_pitch = motor_mount_pitch / 2
        m5_world_x = bracket_dx + motor_plate_length / 2 - motor_m5_x_inset
        half_m5 = motor_m5_pitch / 2

        # Align shank tips in the exploded view and seat all heads on the
        # bracket when assembled. Keep the rings with the bracket in both views
        # because their mating frame is absent.
        bracket_bottom_z = motor_top_z + (BRACKET_GAP if self.exploded else 0)
        bracket_top_z = bracket_bottom_z + motor_plate_thick
        if self.exploded:
            shank_tip_z = bracket_top_z + SCREW_GAP
            m3_under_z = shank_tip_z + BHCS_M3_LENGTH
            m5_under_z = shank_tip_z + self.BHCS_M5_LENGTH
        else:
            m3_under_z = m5_under_z = bracket_top_z
        bracket.move(Location((bracket_dx, 0, (bracket_top_z + bracket_bottom_z) / 2)))

        # M3 screws — 4 at (±half_pitch, ±half_pitch). Identity
        # rotation: head at +Z, shank at -Z.
        m3_positions = [
            (-half_pitch, -half_pitch),
            (-half_pitch, half_pitch),
            (half_pitch, -half_pitch),
            (half_pitch, half_pitch),
        ]
        for screw, (sx, sy) in zip(screws_m3, m3_positions, strict=True):
            screw.move(Location((sx, sy, m3_under_z)))

        # M5 screws — 2 at (m5_world_x, ±half_m5).
        m5_positions = [(m5_world_x, -half_m5), (m5_world_x, half_m5)]
        for screw, (sx, sy) in zip(screws_m5, m5_positions, strict=True):
            screw.move(Location((sx, sy, m5_under_z)))

        # Rings: a stack of RING_COUNT spacers per M5 hole, bores on the
        # hole's world XY. Assembled: the stack hangs contiguously from the
        # bracket bottom (standoff = stack_height). Exploded: the stack drops
        # by RING_GAP and each spacer separates by RING_STACK_GAP so the count
        # reads as distinct parts.
        ring_top_z = bracket_bottom_z - (RING_GAP if self.exploded else 0)
        ring_pitch = ring_height + (RING_STACK_GAP if self.exploded else 0)
        rings = []
        for rx, ry in m5_positions:
            for k in range(self.RING_COUNT):
                ring = Ring(self.RING_SPEC).build()
                ring.move(Location((rx, ry, ring_top_z - ring_height - k * ring_pitch)))
                rings.append(ring)

        # The frame uses the spacer stack to offset the bracket from the slot
        # face. The bracket top also seats the pulley.
        self.bracket_bottom_z = bracket_bottom_z
        self.bracket_top_z = bracket_top_z
        self.m5_native_x = m5_world_x
        self.stack_height = stack_height

        return Compound(
            label=self.compound_label,
            children=[
                motor,
                bracket,
                *screws_m3,
                *screws_m5,
                *rings,
            ],
        )
