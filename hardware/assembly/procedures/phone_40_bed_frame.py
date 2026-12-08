"""Attach the phone bed and crossbeams to the underside of the frame.

The beam ends meet the +Y faces of the long extrusions, with the phone
facing the stylus on the -Y side. The beams straddle BED_Z, which sets
the bed position along the frame.
"""

from build123d import Axis, Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_LENGTH,
)
from hardware.assembly.procedures.phone_30_bed_extrusion import PH30BedExtrusion
from hardware.assembly.procedures.tapz_20_solenoid_mount import TZ20SolenoidMount
from hardware.assembly.projection import MAIN_FRAME_VIEW

# The long 2040's 40 mm dimension runs along Y (Y ∈ [-20, +20]). The mechanism
# (solenoid mount, tip) lives on the -Y side, so the frame's underside / bottom
# face is the +Y face at Y = +EXT_THICKNESS (= +20). The beam tops seat there
# and the bed hangs on the +Y side, phone facing back toward the mechanism.
LONG_BOTTOM_Y = +EXT_THICKNESS  # mm — long 2040 bottom (+Y) face, = +20
BED_Z = LONG_LENGTH / 2 - 20  # mm — 20 mm toward the Z=0 end of mid-length
EXPLODE = 60  # mm — exploded: bed dropped along +Y off the face


class PH40BedFrame(BaseAssembly):
    camera = MAIN_FRAME_VIEW
    views = [ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base = TZ20SolenoidMount(exploded=False).build()

        # Rotate phone_30 so its beam-top side (phone_30 +Z) points -Y; beams
        # stay along X and the bed faces -Y toward the mechanism. Then seat
        # the beam tops on the long bottom face at BED_Z.
        bed = PH30BedExtrusion(exploded=False).build()
        bed = bed.rotate(Axis.X, 90)
        bed.move(Location((0, LONG_BOTTOM_Y, BED_Z)))
        if self.exploded:
            bed.move(Location((0, EXPLODE, 0)))

        return Compound(label="phone_40_bed_frame", children=[base, bed])
