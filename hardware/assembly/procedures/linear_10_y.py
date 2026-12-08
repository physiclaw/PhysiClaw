"""Prepare a Y rail and slider with a fastener in every rail mounting hole.

Each M3 button-head screw seats in a rail counterbore. A hammer T-nut
hangs loosely from its tip so the nuts can enter the extrusion slot when
the rail is mounted. X and Y rails share this layout.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0, BaseAssembly
from hardware.assembly.projection import FRONT_LEFT_HIGH
from hardware.assembly.travel_ranges import Y_RAIL_LENGTH
from hardware.parts.standard.mgn9h import (
    MGN9H,
    rail_cbore_floor_z,
    rail_hole_xs,
)
from hardware.parts.standard.mgn9h import (
    slider_position as default_slider_position,
)
from hardware.parts.standard.screw import Screw
from hardware.parts.standard.t_nut import (
    HAMMER_TOTAL_HEIGHT,
    TNut,
)
from hardware.parts.standard.t_nut import (
    LENGTHS as TNUT_LENGTHS,
)

RAIL_LENGTH = Y_RAIL_LENGTH  # mm — MGN9H rail length — see assembly/travel_ranges.py
BHCS_LENGTH = 8  # mm — M3 BHCS underhead length
TNUT_LOOSE_ENGAGEMENT = 1  # mm — assembled: shank depth inside the bore at
#      loose hang (a few threads — the bundle is
#      ready to drop onto an extrusion slot)
SCREW_EXPLODE = 20  # mm — exploded: screws lifted above rail top
TNUT_EXPLODE = 15  # mm — exploded: t-nuts dropped below loose hang


class LI10Y(BaseAssembly):
    # Slider position runs from 0 at −X to 1 at +X. Screw positions follow the
    # rail holes, and the subclass module determines the filename.
    compound_label: str = "linear_10_y"
    rail_length: float = RAIL_LENGTH
    slider_position: float = default_slider_position
    camera = FRONT_LEFT_HIGH
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        mgn = MGN9H(
            rail_length=self.rail_length,
            slider_position=self.slider_position,
        ).build()

        screw_xs = rail_hole_xs(self.rail_length)  # a screw in every hole

        tnut_length = TNUT_LENGTHS["hammer"]

        # T-nut hangs loosely from the shank tip with only
        # TNUT_LOOSE_ENGAGEMENT mm of shank inside the bore. The
        # bore's far end (boss top, at t-nut native Y =
        # HAMMER_TOTAL_HEIGHT) maps to rail Z = origin.z +
        # HAMMER_TOTAL_HEIGHT via the placement plane (native +Y →
        # rail +Z); solving for origin.z gives the loose-hang z.
        screw_z_seated = rail_cbore_floor_z  # underhead on the cbore floor
        shank_tip_z = screw_z_seated - BHCS_LENGTH
        tnut_z_loose = shank_tip_z + TNUT_LOOSE_ENGAGEMENT - HAMMER_TOTAL_HEIGHT
        if self.exploded:
            screw_z = screw_z_seated + SCREW_EXPLODE
            tnut_z = tnut_z_loose - TNUT_EXPLODE
        else:
            screw_z = screw_z_seated
            tnut_z = tnut_z_loose

        attachments = []
        for sx in screw_xs:
            screw = Screw("BHCS", "M3", BHCS_LENGTH).build()
            screw.move(Location((sx, 0, screw_z)))
            attachments.append(screw)

            nut = TNut("hammer", "M3").build()
            nut.move(
                Location(
                    Plane(
                        origin=(sx - tnut_length / 2, 0, tnut_z),
                        x_dir=(0, 1, 0),
                        z_dir=(1, 0, 0),
                    )
                )
            )
            attachments.append(nut)

        return Compound(label=self.compound_label, children=[mgn, *attachments])
