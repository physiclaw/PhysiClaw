"""Mount the front idler block on the left frame member.

The screw in the offset slot lines up with the lower preloaded T-nut.
The nut pocket faces world +Z so the block extends toward the interior
of the frame.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_BOT_GAP,
    SHORT_LENGTH,
)
from hardware.assembly.procedures.idler_22_ru import ID22Ru
from hardware.assembly.procedures.idler_30_ld import ID30Ld
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.custom.idler_mount_front import (
    slot_center_y,
)
from hardware.parts.custom.idler_mount_front import (
    thickness as block_thickness,
)

LD_EXPLODE = 40  # mm — exploded: outboard air gap, slot face → ld block bottom


class ID31Ld(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(50.88, -36.72, 60.03)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Base layer — always assembled. Bundles frame + LU/RU mounts
        # + their brackets; this step adds the LD mount on top.
        base_compound = ID22Ru(exploded=False).build()

        half_w = SHORT_LENGTH / 2 + EXT_THICKNESS / 2
        slot_face_y = -EXT_THICKNESS
        # Bottom standard t-nut on long_left — the LD block engages
        # this one. The frame layout puts the bottom tnut LONG_BOT_GAP
        # above the frame's bottom edge (world z = 0), so its center
        # is at world z = LONG_BOT_GAP.
        ld_tnut_world_z = LONG_BOT_GAP

        # LD pulley mount — orient native +X → world +X, native +Z
        # (top face) → world -Y (outboard, same as LU/RU), and derived
        # native +Y → world +Z (back face / captive-nut side toward the
        # frame top). The block's frame-mount M5 BHCS sits at native
        # (0, slot_center_y, …) and exits the bottom face along native
        # -Z → world +Y; align that exit with the bottom t-nut and the
        # bottom face with the slot.
        if self.exploded:
            block_center_y = slot_face_y - block_thickness / 2 - LD_EXPLODE
        else:
            block_center_y = slot_face_y - block_thickness / 2
        # BHCS is off-centre in the block (native y = slot_center_y, < 0),
        # so the block origin sits above the t-nut by -slot_center_y in
        # world Z to land the BHCS on the t-nut.
        block_center_z = ld_tnut_world_z - slot_center_y

        ld_compound = ID30Ld(exploded=False).build()
        ld_compound.move(
            Location(
                Plane(
                    origin=(-half_w, block_center_y, block_center_z),
                    x_dir=(
                        1,
                        0,
                        0,
                    ),  # native +X → world +X (block X along extrusion narrow dir)
                    z_dir=(0, -1, 0),  # native +Z (top face) → world -Y (outboard)
                )
            )
        )  # → native +Y → world +Z (back face up)

        return Compound(
            label="idler_31_ld",
            children=[
                base_compound,
                ld_compound,
            ],
        )
