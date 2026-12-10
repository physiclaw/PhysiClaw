"""Seat the phone bed on its two crossbeams.

The beams run along X, one under each pair of mounting ears. The hammer
T-nuts on the ears engage the upper beam slots. The fasteners at the beam
ends remain available for attaching the bed to the frame.
"""

from build123d import Axis, Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, BaseAssembly
from hardware.assembly.procedures.phone_10_extrusion import (
    BEAM_LENGTH,
    PH10Extrusion,
)
from hardware.assembly.procedures.phone_20_bed_tnut import PH20BedTnut
from hardware.assembly.projection import FRONT_LEFT_HIGH, Camera
from hardware.parts.custom.phone_bed import ear_y_center
from hardware.parts.standard.extrusion_spec import half_x_1020 as BEAM_TOP_Y

BED_EXPLODE = 40  # mm — exploded: bed assembly lifted off the beams in +Z


class PH30BedExtrusion(BaseAssembly):
    camera = [FRONT_LEFT_HIGH, Camera(-5.56, 49.21, 4.80)]
    views = [ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Two cross-beams: length along X (centered on X = 0), top face at
        # z = 0, one under each ear row at Y = ±ear_y_center.
        beams = []
        for sy in (-1, 1):
            beam = PH10Extrusion(exploded=False).build()
            beam = beam.rotate(Axis.X, 90).rotate(Axis.Z, 90)
            beam.move(Location((-BEAM_LENGTH / 2, sy * ear_y_center, -BEAM_TOP_Y)))
            beams.append(beam)

        # Bed assembly seated on the beam tops (bottom face at z = 0); its
        # hammer nuts reach down into the slots.
        bed = PH20BedTnut(exploded=False).build()
        if self.exploded:
            bed.move(Location((0, 0, BED_EXPLODE)))

        return Compound(label="phone_30_bed_extrusion", children=[*beams, bed])
