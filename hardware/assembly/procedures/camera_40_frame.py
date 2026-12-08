"""Mount the camera arm on the outward (+X) face of the right frame extrusion.

The bracket's deck sits against the extrusion, with its hammer T-nut in
the bed-side slot. The bracket's local +Z maps to world +X and its bend
runs along world Z.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, ASSEMBLED_CAM1, BaseAssembly
from hardware.assembly.procedures.board_40_teflon import BO40Teflon
from hardware.assembly.procedures.camera_30_mount import Camera30Mount
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.assembly.travel_ranges import X_EXTRUSION_LENGTH
from hardware.parts.standard.extrusion import leg
from hardware.parts.standard.t_nut import HAMMER_TOTAL_HEIGHT

# The inner face of the right member meets the end of the short extrusion.
# Two half-widths (leg) separate its inner and outer faces.
LONG_CENTER_X = X_EXTRUSION_LENGTH / 2 + leg
FACE_X = LONG_CENTER_X + leg  # outward +X face
SLOT_Y = 10  # the second (lower, +Y / bed-side) slot
MOUNT_Z = 147.5  # mm — fixed camera mounting position along the long extrusion
DECK_HOLE_X = 15  # bracket-local X of the deck hole
EXPLODE = 70  # mm — exploded: arm pulled out +X off the face

# Place the deck hole on the chosen slot at MOUNT_Z. In camera_10 the
# underside of the deck sits at local Z = HAMMER_TOTAL_HEIGHT. Subtract
# that offset here so the deck touches FACE_X and the nut lies in the slot.
CAMERA_PLACEMENT = Plane(
    origin=(FACE_X - HAMMER_TOTAL_HEIGHT, SLOT_Y - DECK_HOLE_X, MOUNT_Z),
    x_dir=(0, 1, 0),  # bracket +X → world +Y
    z_dir=(1, 0, 0),  # bracket +Z → world +X
)


class Camera40Frame(BaseAssembly):
    compound_label = "camera_40_frame"
    camera = [MAIN_FRAME_VIEW, Camera(35.39, -56.69, 45.46)]
    views = [ASSEMBLED_CAM0, ASSEMBLED_CAM1]

    def _build(self) -> Compound:
        base = BO40Teflon(exploded=False).build()

        cam = Camera30Mount(exploded=False).build()
        cam.move(Location(CAMERA_PLACEMENT))
        if self.exploded:
            cam.move(Location((EXPLODE, 0, 0)))

        return Compound(label=self.compound_label, children=[base, cam])
