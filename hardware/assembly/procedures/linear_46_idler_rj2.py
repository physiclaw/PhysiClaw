"""Build the upper toothed idler for the right XY joint (RJ2).

A spacer beneath the washer raises the idler. At installation the shoulder
screw engages an M4 square nut in the joint's slanted pocket.
"""

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0
from hardware.assembly.procedures.linear_40_idler_lj1 import LI40IdlerLj1


class LI46IdlerRj2(LI40IdlerLj1):
    compound_label = "linear_46_idler_rj2"
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]
    toothed = True
