"""Seat the camera's threaded socket on the gooseneck's 1/4-20 stud.

The socket rests against the stud collar. Rotating the body about the stud
sets the camera heading without moving the socket center.
"""

from build123d import Axis, Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0, BaseAssembly
from hardware.assembly.procedures.camera_20_gooseneck import Camera20Gooseneck
from hardware.assembly.projection import Camera
from hardware.parts.standard.camera import (
    Camera as CameraPart,
)
from hardware.parts.standard.camera import (
    height as CAM_H,
)
from hardware.parts.standard.camera import (
    width as CAM_W,
)

CAM_MOUNT_GAP = 20  # mm — exploded: camera slid off the stud along the mount axis


class Camera30Mount(BaseAssembly):
    compound_label = "camera_30_mount"
    camera = [Camera(-14.11, -7.34, 88.02), Camera(-10.74, 22.98, 88.54)]
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Embed the camera_20 gooseneck sub-assembly in its assembled form (only
        # this step's new part — the camera — explodes); it exposes the
        # male-stud mount seat (stud_base / stud_axis).
        goose = Camera20Gooseneck(exploded=False)
        base = goose.build()  # bracket + fasteners + gooseneck
        stud_base, stud_axis = goose.stud_base, goose.stud_axis

        cam = CameraPart().build()
        # Seat the camera's 1/4-20 female socket (the centre of its +Y face) on
        # the gooseneck's male stud. Map that local socket frame onto a world
        # frame at the stud base whose +Z opposes the stud axis, so the mouth
        # faces the stud and the body hangs off along the stud direction.
        socket = Plane(
            origin=(0, CAM_W / 2, CAM_H / 2), x_dir=(1, 0, 0), z_dir=(0, 1, 0)
        )
        ax = stud_axis
        gap = CAM_MOUNT_GAP if self.exploded else 0
        origin = tuple(b + a * gap for b, a in zip(stud_base, ax, strict=True))
        target = Plane(origin=origin, x_dir=(1, 0, 0), z_dir=tuple(-a for a in ax))
        cam.move(Location(target) * Location(socket).inverse())

        # Spin the camera 90° about the stud (mount) axis: the socket centre is
        # on the axis, so it stays seated while the camera's heading rotates.
        cam = cam.rotate(Axis(origin, ax), 90)

        return Compound(label=self.compound_label, children=[base, cam])
