"""Prepare one 1020 crossbeam for attaching the phone bed to the frame.

At each end an M5 button-head screw enters from below. A hammer T-nut
above the beam faces down toward the screw and will engage a slot in
the underside of a long frame member.
"""

from build123d import Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM1, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.projection import FRONT_LEFT_HIGH, Camera
from hardware.assembly.travel_ranges import PHONE_BED_BEAM_LENGTH
from hardware.parts.standard.extrusion import (
    Extrusion1020,
    end_hole_offset,
)
from hardware.parts.standard.extrusion import (
    half_x_1020 as BEAM_TOP_Y,  # section height (native Y of the top face)
)
from hardware.parts.standard.screw import Screw
from hardware.parts.standard.t_nut import HAMMER_TOTAL_HEIGHT, LENGTHS, TNut

BEAM_LENGTH = (
    PHONE_BED_BEAM_LENGTH  # mm — Extrusion1020 length — see assembly/travel_ranges.py
)
BHCS_LENGTH = 16  # mm — BHCS M5 underhead length
SCREW_EXPLODE = 55  # mm — exploded: screw drops below the beam
NUT_EXPLODE = 25  # mm — exploded: nut lifts above the beam

# Native Z of the two end holes (Extrusion1020 drills them at end_hole_offset
# from each end face).
HOLE_POSITIONS = (end_hole_offset, BEAM_LENGTH - end_hole_offset)


class PH10Extrusion(BaseAssembly):
    camera = [FRONT_LEFT_HIGH, Camera(138.99, 20.09, -98.56)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        beam = Extrusion1020(length=BEAM_LENGTH, hole=True).build()

        hammer_len = LENGTHS["hammer"]
        screws, nuts = [], []
        for hole_z in HOLE_POSITIONS:
            # BHCS, head down / shank up: rotation (90, 0, 0) maps the screw's
            # local +Z (head) to native -Y and its shank to +Y. Seating plane
            # at the beam underside (native Y = 0).
            screw = Screw("BHCS", "M5", BHCS_LENGTH).build()
            screw_y = -SCREW_EXPLODE if self.exploded else 0
            screw.move(Location((0, screw_y, hole_z), (90, 0, 0)))
            screws.append(screw)

            # Hammer T-nut, upside down: rotation (180, 0, 0) flips it so the
            # boss/mouth (native +Y, screw-entry side) faces down toward the
            # beam. Translate so the mouth sits on the top face and the bore
            # lands on the screw axis (native bore at z = length / 2).
            nut = TNut("hammer", "M5").build()
            nut_y = (
                BEAM_TOP_Y + HAMMER_TOTAL_HEIGHT + (NUT_EXPLODE if self.exploded else 0)
            )
            nut.move(Location((0, nut_y, hole_z + hammer_len / 2), (180, 0, 0)))
            nuts.append(nut)

        return Compound(label="phone_10_extrusion", children=[beam, *screws, *nuts])
