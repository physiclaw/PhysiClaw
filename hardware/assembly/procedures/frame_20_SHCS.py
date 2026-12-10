"""Join the four preloaded frame members with eight M6 socket-head screws.

At each corner two screws pass through counterbores in the long member
and into the end bores of the short member.
"""

from build123d import Compound, LinearJoint, RigidJoint

from hardware.assembly.base import EXPLODED_CAM0, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import FR10ExtrusionTnut
from hardware.assembly.projection import MAIN_FRAME_VIEW
from hardware.parts.standard.extrusion import CB_LABELS, cb_head_depth
from hardware.parts.standard.screw import Screw

FRAME_GAP = 30  # mm — exploded: horizontal gap between long and short
SCREW_EXPLODE = -35  # mm — exploded: negative LinearJoint position = outboard
SHCS_LENGTH = 20  # mm — SHCS M6 underhead length


class FR20SHCS(BaseAssembly):
    camera = MAIN_FRAME_VIEW
    views = [EXPLODED_CAM0]

    def _build(self) -> Compound:
        # Frame geometry (extrusions + seated nuts) comes from the
        # preload step. separation chooses the explode amount;
        # screw_position chooses outboard (exploded) vs seated.
        screw_position: float
        if self.exploded:
            separation, screw_position = FRAME_GAP, SCREW_EXPLODE
        else:
            separation, screw_position = 0, cb_head_depth

        preload = FR10ExtrusionTnut(separation=separation)
        preload_compound = preload.build()
        long_left_ext, _ = preload.frame_parts["long_left"]
        long_right_ext, _ = preload.frame_parts["long_right"]

        # 8 SHCS M6 — one per counterbore on each long. The longs have
        # already been moved as part of preload.build, so connect_to
        # here picks up their world transforms.
        screws = []
        for long_ext in (long_left_ext, long_right_ext):
            for cb in CB_LABELS:
                screw = Screw("SHCS", "M6", SHCS_LENGTH).build()
                slot, head = long_ext.joints[cb], screw.joints["head"]
                assert isinstance(slot, LinearJoint) and isinstance(head, RigidJoint)
                slot.connect_to(
                    head,
                    position=screw_position,
                )
                screws.append(screw)

        return Compound(
            label="frame_20_SHCS",
            children=[
                preload_compound,
                *screws,
            ],
        )
