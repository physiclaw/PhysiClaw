"""Thread the gooseneck's female socket onto the camera bracket's 1/4-20 screw.

The socket seats against the hex nut. The opposite end exposes a stud for
the camera. Only the gooseneck moves in the exploded view.
"""

from build123d import Axis, Compound

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0, BaseAssembly
from hardware.assembly.procedures.camera_10_bracket import Camera10Bracket
from hardware.assembly.projection import Camera
from hardware.parts.standard.gooseneck import (
    Gooseneck,
    female_collar_len,
    male_collar_len,
)
from hardware.parts.standard.nut import SPECS as NUT_SPECS

NUT_THICK = NUT_SPECS["hex"]["1/4-20"]["thickness"]  # mm — hex nut height
# After the half turn about the screw, the male end is displaced from the
# female end along bracket -Z and -X. camera_40 maps those directions to
# world -X (toward the bed's centerline) and -Y, respectively.
GOOSE_REACH = 100  # mm of reach along bracket -Z after rotation
GOOSE_RISE = 150  # mm of displacement along bracket -X
GOOSE_GAP = 16  # mm — exploded: gooseneck slid off the stud along −X


class Camera20Gooseneck(BaseAssembly):
    compound_label = "camera_20_gooseneck"
    camera = [Camera(-14.11, -7.34, 88.02), Camera(-10.74, 22.98, 88.54)]
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Embed the camera_10 bracket sub-assembly in its assembled form (only
        # this step's new part — the gooseneck — explodes); it exposes the
        # camera-screw anchors (cam_y / cam_z / cam_offset).
        bracket = Camera10Bracket(exploded=False)
        base = bracket.build()  # bracket + frame fasteners + 1/4-20 screw + hex nut
        cam_y, cam_z, cam_offset = bracket.cam_y, bracket.cam_z, bracket.cam_offset

        # The screw protrudes beyond the hex nut on the -X face. The
        # socket opens toward +X and its mouth rests against the nut.
        nut_back_x = -cam_offset - NUT_THICK
        mouth_x = nut_back_x - (GOOSE_GAP if self.exploded else 0)

        female_pt = (mouth_x - female_collar_len, cam_y, cam_z)
        male_pt = (female_pt[0] - GOOSE_RISE, cam_y, cam_z + GOOSE_REACH)
        goose = Gooseneck(
            point1=male_pt,
            direction1=(0, 0, -1),  # male stud points +Z (up)
            point2=female_pt,
            direction2=(1, 0, 0),  # female mouth opens +X onto the stud
        ).build()

        # Swing the neck to the other side of the bracket while keeping its
        # female socket centered on the screw.
        goose = goose.rotate(Axis((female_pt[0], cam_y, cam_z), (1, 0, 0)), 180)

        # camera_30 seats the camera against the collar. After the half turn,
        # the collar and stud extend from the male endpoint along bracket -Z.
        self.stud_base = (male_pt[0], cam_y, cam_z - GOOSE_REACH - male_collar_len)
        self.stud_axis = (0.0, 0.0, -1.0)

        return Compound(label=self.compound_label, children=[base, goose])
