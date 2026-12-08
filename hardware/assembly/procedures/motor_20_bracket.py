"""Fit the bracket and spacers to the right motor (motor B).

The cable connector faces outward when the bracket is mounted. A 12 mm
spacer under each M5 mounting screw sets the motor standoff for the upper
belt plane.
"""

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1
from hardware.assembly.procedures.motor_10_bracket import MO10Bracket
from hardware.assembly.projection import FRONT_LEFT_HIGH, Camera


class MO20Bracket(MO10Bracket):
    compound_label = "motor_20_bracket"
    RING_SPEC = (
        "M6x12x12"  # single 12 mm spacer → Motor B pulley on the UPPER belt plane
    )
    BHCS_M5_LENGTH = 20  # mm — longer screw spans the 12 mm spacer
    motor_z_rotation = 0  # plug on native -Y → world +X (RIGHT) when frame-mounted
    camera = [FRONT_LEFT_HIGH, Camera(-16.50, 15.07, 1.95)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]
