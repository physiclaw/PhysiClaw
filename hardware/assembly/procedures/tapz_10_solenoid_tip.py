"""Seat the stylus tip on the lower rod of the solenoid.

In the exploded view the solid outline shows the tip below the rod,
and the dashed outline shows its final position on the grooved end.
"""

from build123d import MM, Compound, Location, RigidJoint

from hardware.assembly.base import (
    ASSEMBLED_CAM1,
    EXPLODED_CAM1,
    GHOST_LABEL,
    SOLID_LABEL,
    BaseAssembly,
)
from hardware.assembly.projection import FRONT_LEFT_LOW_R70, Camera
from hardware.parts.standard.solenoid import Solenoid
from hardware.parts.standard.tip import Tip

PREP_OFFSET_Z = -25  # mm — prep tip dropped below the seated position


class TZ10SolenoidTip(BaseAssembly):
    camera = [FRONT_LEFT_LOW_R70, Camera(-36.53, 5.28, 3.80)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM1]
    # Round stroke caps turn tiny projection remnants on each coil into dots.
    min_spline_length = 0.005 * MM

    def _build(self) -> Compound:
        solenoid = Solenoid().build()
        seated = Tip().build()
        mount, tip = solenoid.joints["tip_mount"], seated.joints["solenoid_mount"]
        assert isinstance(mount, RigidJoint) and isinstance(tip, RigidJoint)
        mount.connect_to(tip)

        if not self.exploded:
            return Compound(label="tapz_10_solenoid_tip", children=[solenoid, seated])

        # Exploded: a second tip in prep position becomes the solid layer;
        # the seated tip becomes the ghost destination marker.
        prep = Tip().build()
        tip = prep.joints["solenoid_mount"]
        assert isinstance(tip, RigidJoint)
        mount.connect_to(tip)
        prep.move(Location((0, 0, PREP_OFFSET_Z)))
        return Compound(
            label="tapz_10_solenoid_tip",
            children=[
                Compound(label=SOLID_LABEL, children=[solenoid, prep]),
                Compound(label=GHOST_LABEL, children=[seated]),
            ],
        )
