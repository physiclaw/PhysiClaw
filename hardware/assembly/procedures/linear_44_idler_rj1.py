"""Build the lower smooth idler for the right XY joint (RJ1).

A washer sits directly on the joint face. At installation the shoulder
screw engages an M4 square nut in the joint's front pocket.
"""

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0
from hardware.assembly.procedures.linear_40_idler_lj1 import LI40IdlerLj1


class LI44IdlerRj1(LI40IdlerLj1):
    compound_label = "linear_44_idler_rj1"
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]
    toothed = False
    include_spacer = False
    shoulder_len = 10  # mm — pairs with the 9 mm washer + idler stack
