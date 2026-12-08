"""Build the lower toothed idler for the left XY joint (LJ2).

A washer sits directly on the joint face. At installation the shoulder
screw engages an M4 square nut in the joint's slanted pocket.
"""

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0
from hardware.assembly.procedures.linear_40_idler_lj1 import LI40IdlerLj1


class LI42IdlerLj2(LI40IdlerLj1):
    compound_label = "linear_42_idler_lj2"
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]
    toothed = True
    include_spacer = False
    shoulder_len = 10  # mm — pairs with the 9 mm washer + idler stack
