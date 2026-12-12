"""Place two slide-in M5 T-nuts in the slot of the 1020 X crossbeam.

The beam length comes from X_BEAM_LENGTH. When the beam is centered on
the frame, each nut bore lines up with the large countersink in its XY
joint. The nut wings seat against the shoulders inside the slot. The
exploded view slides each nut toward the nearer end of the beam.
"""

from build123d import Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM1, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    SHORT_LENGTH,
)
from hardware.assembly.projection import FRONT_LEFT_HIGH, Camera
from hardware.assembly.travel_ranges import X_BEAM_LENGTH as X_BEAM_LENGTH
from hardware.parts.custom.xy_joint_left import big_csk_x, csk_center_x
from hardware.parts.standard.extrusion import Extrusion1020
from hardware.parts.standard.t_nut import (
    ENGAGEMENT_Y as TNUT_ENGAGEMENT_Y,
)
from hardware.parts.standard.t_nut import (
    LENGTHS as TNUT_LENGTHS,
)
from hardware.parts.standard.t_nut import (
    TNut,
)

# X_BEAM_LENGTH (Extrusion1020 length) — see assembly/travel_ranges.py
TNUT_EXPLODE = 30  # mm — exploded: each t-nut slid further toward open end

# 1020 native Y of the cavity ceiling (where standard t-nut wings
# catch from below — the slot narrows above this).
BEAM_CAVITY_TOP_Y_NATIVE = 8

# Each joint's local X axis points toward world −X.
_half_w = (SHORT_LENGTH + EXT_THICKNESS) / 2
SCREW_SPACING = 2 * (_half_w + csk_center_x - big_csk_x)

# T-nut centers in 1020 native Z (= world X after placement, with
# the 1020 centered on world X = 0).
_end_gap = (X_BEAM_LENGTH - SCREW_SPACING) / 2
TNUT_POSITIONS = (_end_gap, X_BEAM_LENGTH - _end_gap)


class LI30X(BaseAssembly):
    camera = [FRONT_LEFT_HIGH, Camera(138.99, 20.09, -98.56)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        beam = Extrusion1020(length=X_BEAM_LENGTH).build()

        # Origin Y so the t-nut wings (native Y = engagement_y) sit
        # at the 1020 cavity ceiling (where the slot narrows).
        tnut_engagement_y = TNUT_ENGAGEMENT_Y["standard"]
        tnut_origin_y = BEAM_CAVITY_TOP_Y_NATIVE - tnut_engagement_y
        tnut_length = TNUT_LENGTHS["standard"]

        tnuts = []
        for tnut_native_z in TNUT_POSITIONS:
            # Exploded: slide toward the nearest open end of the 1020.
            if self.exploded:
                if tnut_native_z < X_BEAM_LENGTH / 2:
                    z_center = tnut_native_z - TNUT_EXPLODE
                else:
                    z_center = tnut_native_z + TNUT_EXPLODE
            else:
                z_center = tnut_native_z
            # T-nut bore is at native (0, _, length/2); offset origin
            # so the bore center lands at z_center.
            nut = TNut("standard", "M5").build()
            nut.move(Location((0, tnut_origin_y, z_center - tnut_length / 2)))
            tnuts.append(nut)

        return Compound(label="linear_30_x", children=[beam, *tnuts])
