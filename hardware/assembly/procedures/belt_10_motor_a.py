"""Route motor A's GT2 belt from the left clamp pocket to the right.

On the lower belt plane the strip passes LJ2, the front-left idler, the
left motor-side idlers and drive pulley, the right motor-side idler, and
RJ1. Both ends fold around posts in the carriage clamp. The exploded view
moves the belt clear of the pulleys and opens the folds to show each tail.
"""

from build123d import Compound, Location

from hardware.assembly.base import EXPLODED_CAM0, BaseAssembly
from hardware.assembly.belt_routing import motor_path
from hardware.assembly.procedures.linear_47_idler_rj2 import LI47IdlerRj2
from hardware.assembly.projection import FRONT
from hardware.parts.standard.belt import Belt

BELT_EXPLODE = 30  # mm — exploded: shift the belt outboard along world -Y
#      so it lifts clear of the pulleys / idlers and the
#      routing reads cleanly from the camera


class BE10MotorA(BaseAssembly):
    camera = FRONT
    views = [EXPLODED_CAM0]

    def __init__(
        self, *, exploded: bool = False, illustrate_clamp: bool = False
    ) -> None:
        super().__init__(exploded=exploded)
        # BELT_10 opens the folds in its exploded view. BELT_20 can request
        # the same spacing while keeping this entire assembly seated.
        self.illustrate_clamp = exploded or illustrate_clamp

    def _build(self) -> Compound:
        base_compound = LI47IdlerRj2(exploded=False).build()
        belt = Belt(
            path=motor_path("A", illustrate_clamp=self.illustrate_clamp), name="motor_a"
        ).build()
        if self.exploded:
            belt.move(Location((0, -BELT_EXPLODE, 0)))
        return Compound(
            label="belt_10_motor_a",
            children=[
                base_compound,
                belt,
            ],
        )
