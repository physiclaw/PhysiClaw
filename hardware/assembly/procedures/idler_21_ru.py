"""Build the right motor-side bracket with the same hardware as the left.

The frame-side screw engages a hammer T-nut. The block-side screw
engages the square nut already seated in the idler mount.
"""

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0
from hardware.assembly.procedures.idler_11_lu import ID11Lu


class ID21Ru(ID11Lu):
    compound_label = "idler_21_ru"
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]
