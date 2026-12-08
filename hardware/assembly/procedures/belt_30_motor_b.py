"""Route motor B's GT2 belt through the upper pockets of the carriage clamp.

The idler route mirrors motor A's across the frame centerline and shifts
to the upper belt plane. The exploded view lifts only motor B's belt away
from the frame and opens its folded ends.
"""

from build123d import Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0, BaseAssembly
from hardware.assembly.belt_routing import motor_path
from hardware.assembly.procedures.belt_20_clamp import BE20Clamp
from hardware.assembly.projection import FRONT
from hardware.parts.standard.belt import Belt

BELT_EXPLODE = 30  # mm — exploded: shift motor B's belt further outboard
#      along world -Y so the routing reads clearly
#      above the existing structure


class BE30MotorB(BaseAssembly):
    camera = FRONT
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base_compound = BE20Clamp(exploded=False).build()
        belt = Belt(
            path=motor_path("B", illustrate_clamp=self.exploded), name="motor_b"
        ).build()
        if self.exploded:
            belt.move(Location((0, -BELT_EXPLODE, 0)))
        return Compound(
            label="belt_30_motor_b",
            children=[
                base_compound,
                belt,
            ],
        )
