"""Fasten the solenoid and stylus tip to the vertical wall of the mount.

Two M3 button-head screws enter from the wall's screen face and engage the
holes in the side of the solenoid. The middle pair in the wall pattern
matches the solenoid hole spacing. The plate sits above the solenoid,
with the stylus pointing along -Z in this subassembly.
"""

from build123d import MM, Compound, Location, Plane

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.tapz_10_solenoid_tip import TZ10SolenoidTip
from hardware.assembly.projection import Camera
from hardware.parts.custom.solenoid_mount import (
    SolenoidMount,
    screen_pattern_base_from_bottom,
    screen_pattern_base_from_left,
    screen_pattern_pair_offset,
    screen_pattern_spacing,
    screen_pattern_y_offsets,
    wall_thickness,
)
from hardware.parts.custom.solenoid_mount import (
    thickness as mount_thickness,
)
from hardware.parts.custom.solenoid_mount import (
    width as mount_width,
)
from hardware.parts.standard.screw import Screw
from hardware.parts.standard.solenoid import (
    depth as solenoid_depth,
)
from hardware.parts.standard.solenoid import (
    outer_w as solenoid_outer_w,
)

BHCS_LENGTH = 6  # mm — M3 BHCS underhead length
MOUNT_EXPLODE = 30  # mm — exploded: mount pulled outboard along world -X
SCREW_EXPLODE = 30  # mm — exploded: each BHCS shank-tip floats this far
#      further outboard along -X, so screws read as
#      separate parts that drop into the wall holes

# ── Middle-column 15 mm-pitch pair in mount native frame ─────────────────────
_MIDDLE_IDX = 2
_face_x = screen_pattern_base_from_left + _MIDDLE_IDX * screen_pattern_spacing
_face_y_lo = (
    screen_pattern_base_from_bottom + screen_pattern_y_offsets[_MIDDLE_IDX] * MM
)
_face_y_hi = _face_y_lo + screen_pattern_pair_offset
_hole_native_z_lo = mount_thickness / 2 + _face_y_lo
_hole_native_z_hi = mount_thickness / 2 + _face_y_hi
_hole_native_z_mid = (_hole_native_z_lo + _hole_native_z_hi) / 2

# ── Mount placement ──────────────────────────────────────────────────────────
# Native +Y → world +X (wall back-face normal points to solenoid), native +Z →
# world -Z (wall extends down from the plate). The solenoid (translated +Y by
# solenoid_depth) has mount holes at world (-outer_w/2, +depth/2, ±7.5); the
# constants below put the wall's middle-column pair at the same coordinates.
MOUNT_ORIGIN_X = -solenoid_outer_w / 2 - mount_width / 2
MOUNT_ORIGIN_Y = +solenoid_depth / 2
MOUNT_ORIGIN_Z = +_hole_native_z_mid

# Screen-face world X in the assembled state — where each BHCS underhead seats.
SCREEN_FACE_X = MOUNT_ORIGIN_X + (mount_width / 2 - wall_thickness)


class TZ11SolenoidAttach(BaseAssembly):
    camera = [Camera(50.69, 32.63, 0.47), Camera(-36.53, 5.28, 3.80)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base_compound = TZ10SolenoidTip(exploded=False).build()
        # Solenoid + tip stay in their native orientation (tip → world -Z);
        # shift +Y by solenoid_depth so the -X face mount holes (native
        # Y = -depth/2) land at world Y = +depth/2, matching the wall's
        # middle-column pair after the mount's native +X → world +Y mapping.
        base_compound.move(Location((0, solenoid_depth, 0)))

        if self.exploded:
            mount_origin_x = MOUNT_ORIGIN_X - MOUNT_EXPLODE
            screw_underhead_x = SCREEN_FACE_X - MOUNT_EXPLODE - SCREW_EXPLODE
        else:
            mount_origin_x = MOUNT_ORIGIN_X
            screw_underhead_x = SCREEN_FACE_X

        mount = SolenoidMount().build()
        mount.move(
            Location(
                Plane(
                    origin=(mount_origin_x, MOUNT_ORIGIN_Y, MOUNT_ORIGIN_Z),
                    x_dir=(0, 1, 0),  # native +X → world +Y
                    z_dir=(0, 0, -1),  # native +Z → world -Z (wall hangs down)
                )
            )
        )  # → derived native +Y → world +X

        # 2 × BHCS M3 × 6 — head bottoms on the screen face; shank drives
        # world +X through the wall and into the solenoid's left-face M3
        # blind holes (1 mm deep).
        screws = []
        for hole_native_z in (_hole_native_z_lo, _hole_native_z_hi):
            screw = Screw("BHCS", "M3", BHCS_LENGTH).build()
            screw.move(
                Location(
                    Plane(
                        origin=(
                            screw_underhead_x,
                            MOUNT_ORIGIN_Y,
                            MOUNT_ORIGIN_Z - hole_native_z,
                        ),
                        x_dir=(0, 0, 1),  # round screw — x_dir choice cosmetic
                        z_dir=(-1, 0, 0),  # native +Z (head) → world -X (screen side)
                    )
                )
            )
            screws.append(screw)

        return Compound(
            label="tapz_11_solenoid_attach",
            children=[
                base_compound,
                mount,
                *screws,
            ],
        )
