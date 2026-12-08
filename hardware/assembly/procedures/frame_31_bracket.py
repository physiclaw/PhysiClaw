"""Reinforce each frame corner with a flat bracket.

Each bracket bridges a long and a short extrusion. Its two hammer T-nuts
engage the slots on the -Y face of the frame.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_LENGTH,
    SHORT_LENGTH,
)
from hardware.assembly.procedures.frame_20_SHCS import FR20SHCS
from hardware.assembly.procedures.frame_30_bracket_tnut import FR30BracketTnut
from hardware.assembly.projection import MAIN_FRAME_VIEW
from hardware.parts.standard.extrusion import cb_end_offset

BRACKET_EXPLODE = 20  # mm — exploded: air gap, slot face → FR30BracketTnut t-nut floor


class FR31Bracket(BaseAssembly):
    camera = MAIN_FRAME_VIEW
    views = [ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Frame layer — always assembled (it's the prior step's result).
        frame = FR20SHCS(exploded=False)
        frame_compound = frame.build()

        top_z = LONG_LENGTH - cb_end_offset
        bot_z = cb_end_offset
        slot_face_y = -EXT_THICKNESS  # outboard face of the longs

        bracket_groups = []
        for sign_x in (-1, 1):
            corner_edge_x = sign_x * (SHORT_LENGTH / 2)
            for corner_z in (top_z, bot_z):
                bt = FR30BracketTnut(exploded=False)
                bt_compound = bt.build()
                # Place the chain relative to the slot face:
                # exploded → t-nut floor BRACKET_EXPLODE outboard (chain
                #            hovers above the slot face, pre-install).
                # assembled → bracket bottom flush with slot face (chain
                #             reaches inboard into the slot cavity).
                if self.exploded:
                    origin_y = slot_face_y - BRACKET_EXPLODE
                else:
                    origin_y = slot_face_y + bt.bracket_bottom_z
                bt_compound.move(
                    Location(
                        Plane(
                            origin=(corner_edge_x, origin_y, corner_z),
                            x_dir=(-sign_x, 0, 0),  # LEFT hole → long side
                            z_dir=(0, -1, 0),  # chain runs outboard
                        )
                    )
                )
                bracket_groups.append(bt_compound)

        return Compound(
            label="frame_31_bracket",
            children=[
                frame_compound,
                *bracket_groups,
            ],
        )
