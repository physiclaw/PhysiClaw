"""Build the two idler stacks on the right motor-side mount (RU).

From the block upward, the left column carries a spacer, washer, and
smooth idler. The right carries a washer and smooth idler twice. Both
use 20 mm shoulders. The left motor-side procedure supplies the shared
block, screw seating, and exploded layout.
"""

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0
from hardware.assembly.procedures.idler_10_lu import Column, ID10Lu
from hardware.parts.base import ModelShape
from hardware.parts.custom.idler_mount_motor import outer_hole_offset
from hardware.parts.standard.pulley import flange_belt_h
from hardware.parts.standard.ring import SPECS as RING_SPECS
from hardware.parts.standard.ring import Ring

WASHER_SPEC = "M5x8x0.5"
SPACER_SPEC = "M5x10x9"
LEFT_SHOULDER_LEN = 20  # mm — covers spacer + washer + idler (18 mm)
RIGHT_SHOULDER_LEN = 20  # mm — covers washer + idler + washer + idler (18 mm)


class ID20Ru(ID10Lu):
    compound_label = "idler_20_ru"
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]

    def _columns(self) -> list[Column]:
        def washer() -> ModelShape:
            return Ring(WASHER_SPEC).build()

        def spacer() -> ModelShape:
            return Ring(SPACER_SPEC).build()

        washer_h = RING_SPECS[WASHER_SPEC]["height"]
        spacer_h = RING_SPECS[SPACER_SPEC]["height"]
        return [
            (
                -outer_hole_offset,
                LEFT_SHOULDER_LEN,
                [
                    (spacer, spacer_h),
                    (washer, washer_h),
                    (self._idler, flange_belt_h),
                ],
            ),
            (
                +outer_hole_offset,
                RIGHT_SHOULDER_LEN,
                [
                    (washer, washer_h),
                    (self._idler, flange_belt_h),
                    (washer, washer_h),
                    (self._idler, flange_belt_h),
                ],
            ),
        ]
