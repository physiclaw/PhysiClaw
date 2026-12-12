"""Mount the belt clamp on the X-rail slider with four M3 button-head screws.

The clamp's recessed slots face outward (world -Y). Their hole pattern is
centered on the slider, and the screw heads seat on the slot floors.
The exploded view moves the clamp and screws outward and widens the gap
between each return tail and the working run.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.belt_routing import (
    CLAMP_ORIGIN_X,
    CLAMP_ORIGIN_Y,
    CLAMP_ORIGIN_Z,
)
from hardware.assembly.belt_routing import (
    SLIDER_MOUNT_X as SLIDER_MOUNT_X,
)
from hardware.assembly.belt_routing import (
    SLIDER_MOUNT_Y as SLIDER_MOUNT_Y,
)
from hardware.assembly.belt_routing import (
    SLIDER_MOUNT_Z as SLIDER_MOUNT_Z,
)
from hardware.assembly.procedures.belt_10_motor_a import BE10MotorA
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.custom.belt_clamp import BeltClamp, slot_depth
from hardware.parts.custom.belt_clamp import thickness as clamp_thickness
from hardware.parts.standard.mgn9h import mount_pitch_x, mount_pitch_y
from hardware.parts.standard.screw import Screw

BHCS_LENGTH = 8  # mm from the underside of the head to the tip
CLAMP_EXPLODE = 30  # mm along world -Y
SCREW_EXPLODE = 30  # mm between the displaced slot floor and screw head


class BE20Clamp(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-9.68, -51.45, -8.14)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base_compound = BE10MotorA(illustrate_clamp=self.exploded).build()

        clamp_origin_y = CLAMP_ORIGIN_Y - (CLAMP_EXPLODE if self.exploded else 0)
        clamp = BeltClamp().build()
        clamp.move(
            Location(
                Plane(
                    origin=(CLAMP_ORIGIN_X, clamp_origin_y, CLAMP_ORIGIN_Z),
                    x_dir=(1, 0, 0),  # clamp length along world +X
                    z_dir=(0, -1, 0),  # recessed face toward world -Y
                )
            )
        )

        # The screw heads seat on the slot floors with the shanks pointing
        # along world +Y into the slider.
        screw_underhead_y = SLIDER_MOUNT_Y - (clamp_thickness - slot_depth)
        if self.exploded:
            screw_underhead_y -= CLAMP_EXPLODE + SCREW_EXPLODE

        screws = []
        for hole_dx in (-mount_pitch_x / 2, +mount_pitch_x / 2):
            for hole_dz in (-mount_pitch_y / 2, +mount_pitch_y / 2):
                screw = Screw("BHCS", "M3", BHCS_LENGTH).build()
                screw.move(
                    Location(
                        Plane(
                            origin=(
                                SLIDER_MOUNT_X + hole_dx,
                                screw_underhead_y,
                                SLIDER_MOUNT_Z + hole_dz,
                            ),
                            x_dir=(1, 0, 0),
                            z_dir=(0, -1, 0),  # native +Z (head) → world -Y
                        )
                    )
                )
                screws.append(screw)

        return Compound(label="belt_20_clamp", children=[base_compound, clamp, *screws])
