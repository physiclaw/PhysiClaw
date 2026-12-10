"""Prepare the corner bracket for the camera arm.

The horizontal face takes an M5 button-head screw and a loosely threaded
hammer T-nut for the frame slot. A 1/4-20 screw passes through the vertical
face and a hex nut, leaving thread exposed for the gooseneck.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.projection import Camera
from hardware.parts.base import ModelShape
from hardware.parts.standard.bracket import (
    CornerBracket,
)
from hardware.parts.standard.bracket import (
    corner_face_depth as face_depth,
)
from hardware.parts.standard.bracket import (
    corner_thickness as plate_thick,
)
from hardware.parts.standard.nut import Nut
from hardware.parts.standard.screw import Screw
from hardware.parts.standard.t_nut import (
    HAMMER_TOTAL_HEIGHT,
    TNut,
)
from hardware.parts.standard.t_nut import (
    LENGTHS as TNUT_LENGTHS,
)

BHCS_LENGTH = 10  # mm — BHCS M5 underhead length (frame side)
CAM_LENGTH = 16  # mm — SHCS 1/4-20 underhead length (camera side)
BRACKET_GAP = 20  # mm — exploded: gap between T-nut tops and the deck bottom
SCREW_GAP = 8  # mm — exploded: gap between deck top and BHCS shank tips
CAM_GAP = 14  # mm — exploded: camera nut slid off along −X (gooseneck side)
CAM_SCREW_GAP = 32  # mm — exploded: SHCS pulled further off the +X install face
HAMMER_LOOSE_ENGAGE = 3  # mm — assembled: BHCS tip threads this far into the
#      hanging T-nut (no extrusion here yet to clamp it)


class Camera10Bracket(BaseAssembly):
    compound_label: str = "camera_10_bracket"
    camera = [Camera(-14.11, -7.34, 88.02), Camera(-10.74, 22.98, 88.54)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        return Compound(label=self.compound_label, children=self._parts())

    def _parts(self) -> list[ModelShape]:
        """Build and place every part, returning them as a flat list.
        Also stashes the camera-screw anchors (``cam_y`` / ``cam_z`` /
        ``cam_offset``) on ``self`` — downstream steps (camera_20) build
        this assembly and read those anchors to mount onto the 1/4-20
        stud."""
        bracket = CornerBracket().build()
        bhcs = Screw("BHCS", "M5", BHCS_LENGTH).build()
        tnut = TNut("hammer", "M5").build()
        cam_screw = Screw("SHCS", "1/4-20", CAM_LENGTH).build()
        cam_nut = Nut("hex", "1/4-20").build()

        hx = face_depth / 2  # horizontal-hole X (centered in depth)
        hammer_half = (
            TNUT_LENGTHS["hammer"] / 2
        )  # centres the T-nut bore under the hole

        # camera_40 uses the underside of the assembled deck as the contact
        # face on the extrusion. The exploded view lifts it away from the nut.
        bracket_z = HAMMER_TOTAL_HEIGHT + (BRACKET_GAP if self.exploded else 0)
        screw_z = (
            bracket_z + plate_thick + (SCREW_GAP + BHCS_LENGTH if self.exploded else 0)
        )
        cam_offset = CAM_GAP if self.exploded else 0  # nut / gooseneck side (−X)
        cam_screw_offset = CAM_SCREW_GAP if self.exploded else 0  # SHCS side (+X)

        bracket.move(Location((0, 0, bracket_z)))
        bhcs.move(Location((hx, 0, screw_z)))

        # ── Frame side: hammer T-nut on the BHCS shank ────────────────────────
        # Center the bore under the deck hole with the boss facing up.
        # Before installation the nut hangs on the screw tip. In the
        # exploded view its base stays at Z = 0 as the bracket lifts.
        if self.exploded:
            tnut_z = 0.0
        else:
            screw_tip_z = screw_z - BHCS_LENGTH
            tnut_z = screw_tip_z + HAMMER_LOOSE_ENGAGE - HAMMER_TOTAL_HEIGHT
        tnut.move(
            Location(
                Plane(
                    origin=(hx, hammer_half, tnut_z),
                    x_dir=(1, 0, 0),
                    z_dir=(0, -1, 0),
                )
            )
        )

        # ── Camera side: 1/4-20 SHCS + hex nut through the centered hole ──────
        # The vertical-face hole sits at world (x 0..plate_thick, y = 0,
        # z = face_depth/2). The screw axis is along X with its head on the
        # +X face and the hex nut clamping the −X face.
        cam_z = bracket_z + face_depth / 2
        cam_screw.move(
            Location(
                Plane(
                    origin=(plate_thick + cam_screw_offset, 0, cam_z),
                    x_dir=(0, 1, 0),
                    z_dir=(1, 0, 0),  # head along +X, shank into the plate (−X)
                )
            )
        )
        cam_nut.move(
            Location(
                Plane(
                    origin=(-cam_offset, 0, cam_z),
                    x_dir=(0, 1, 0),
                    z_dir=(-1, 0, 0),  # bore coaxial with the screw, on the −X face
                )
            )
        )

        # Camera-screw anchors for downstream steps: the stud axis is world
        # −X through (cam_y, cam_z) with its head on the +X face; cam_offset
        # is the per-variant X explode shift (0 when assembled).
        self.cam_y = 0
        self.cam_z = cam_z
        self.cam_offset = cam_offset

        return [bracket, bhcs, tnut, cam_screw, cam_nut]
