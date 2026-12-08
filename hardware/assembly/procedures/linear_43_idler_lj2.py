"""Mount the lower toothed idler on the left XY joint (LJ2).

The stack seats on the joint face. Its shoulder screw passes through the
joint into the square nut in the slanted pocket. In the exploded view the
idler moves along world -Y and the nut moves perpendicular to the slanted face.
"""

from build123d import Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.linear_41_idler_lj1 import LI41IdlerLj1
from hardware.assembly.procedures.linear_42_idler_lj2 import LI42IdlerLj2
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.standard.nut import SPECS as NUT_SPECS
from hardware.parts.standard.nut import Nut

BUNDLE_EXPLODE = 35  # mm — exploded: bundle lifted along world -Y (outboard)
NUT_EXPLODE = 25  # mm — exploded: nut slid along +slant_z_dir (pocket opening)


class LI43IdlerLj2(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(49.74, -63.86, 54.41)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base = LI41IdlerLj1(exploded=False)
        base_compound = base.build()

        joint = base.joint_base
        self.joint_base = joint  # forwarded for downstream idler procedures.
        bundle_origin = joint.extra_hole2_world_centers[
            0
        ]  # LEFT joint top, on extra_hole2
        pocket_center = joint.slant_pocket_world_centers[0]  # LEFT joint slant pocket
        slant_x_w = joint.slant_x_dir_worlds[0]  # slant edge dir in world
        slant_z_w = joint.slant_z_dir_worlds[0]  # slant face normal in world
        nut_thickness = NUT_SPECS["square"]["M4"]["thickness"]

        # Bundle: install face (native z=0) on joint top at extra_hole2;
        # shoulder/idler stack along world -Y (outboard) — same
        # orientation as the LJ1 bundle.
        bundle_y = (
            bundle_origin[1] - BUNDLE_EXPLODE if self.exploded else bundle_origin[1]
        )
        bundle = LI42IdlerLj2(exploded=False).build()
        bundle.move(
            Location(
                Plane(
                    origin=(bundle_origin[0], bundle_y, bundle_origin[2]),
                    x_dir=(1, 0, 0),
                    z_dir=(0, -1, 0),  # bundle native +Z (shoulder-up) → world -Y
                )
            )
        )

        # M4 square nut in the slant pocket. Nut native frame: bore on
        # +Z, bottom face (z=0) is the full square, top face
        # (z=thickness) is chamfered. Placement plane z_dir = +Y maps
        # nut native +Z → world +Y, so chamfer lands on world +Y
        # (inboard) and the FLAT face lands on world -Y (outboard /
        # camera-facing). x_dir = slant_x_dir_world rotates the nut
        # about its bore so the square sides align with the slant edge
        # — derived y_dir then points along -slant_z_dir (into the
        # pocket depth), so the nut fits inside the rotated pocket.
        # Origin XZ = bolt XZ (bolt thread through bore center); origin
        # Y = pocket Y center - thickness/2 (nut centered in pocket
        # along the bore axis).
        nut_origin = [
            bundle_origin[0],
            pocket_center[1] - nut_thickness / 2,
            bundle_origin[2],
        ]
        if self.exploded:
            nut_origin[0] += NUT_EXPLODE * slant_z_w[0]
            nut_origin[1] += NUT_EXPLODE * slant_z_w[1]
            nut_origin[2] += NUT_EXPLODE * slant_z_w[2]

        nut = Nut("square", "M4").build()
        nut.move(
            Location(
                Plane(
                    origin=tuple(nut_origin),
                    x_dir=slant_x_w,
                    z_dir=(0, 1, 0),
                )
            )
        )

        return Compound(
            label="linear_43_idler_lj2",
            children=[
                base_compound,
                bundle,
                nut,
            ],
        )
