"""Build the raised smooth idler for the left XY joint (LJ1).

The stack starts at local Z = 0 on the joint face and grows along +Z.
A spacer lifts the washer and idler to the upper belt plane. The screw
shoulder spans the stack, and its M4 thread extends into a captive square
nut added when the stack is mounted. The other joint idlers reuse this
layout with their own tooth profile, spacer choice, and shoulder length.
"""

from build123d import Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM0, BaseAssembly
from hardware.assembly.projection import FRONT_LEFT_HIGH
from hardware.parts.base import ModelShape
from hardware.parts.standard.pulley import Pulley2GT20T, flange_belt_h
from hardware.parts.standard.ring import SPECS as RING_SPECS
from hardware.parts.standard.ring import Ring
from hardware.parts.standard.screw import SHOULDER_DIMS, Screw

WASHER_SPEC = "M5x8x0.5"
SPACER_SPEC = "M5x10x9"
EXPLODE_SEPARATION = 5  # mm — exploded: air between adjacent stack parts
SCREW_GAP = 12  # mm — exploded: idler exploded top → screw thread tip


class LI40IdlerLj1(BaseAssembly):
    compound_label: str = "linear_40_idler_lj1"
    toothed: bool = False
    include_spacer: bool = True
    shoulder_len: int = 20  # mm — pairs with the 18 mm spacer+washer+idler stack
    camera = FRONT_LEFT_HIGH
    views = [EXPLODED_CAM0, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        washer_h = RING_SPECS[WASHER_SPEC]["height"]
        spacer_h = RING_SPECS[SPACER_SPEC]["height"]
        thread_len = SHOULDER_DIMS["M4"]["thread_len"]

        # Bottom→top order. Each entry: (part, axial height). The
        # bottom face (z = 0) is the install face that lands on the host.
        stack: list[tuple[ModelShape, float]] = []
        if self.include_spacer:
            stack.append((Ring(SPACER_SPEC).build(), spacer_h))
        stack.append((Ring(WASHER_SPEC).build(), washer_h))
        stack.append(
            (
                Pulley2GT20T(kind="idler", toothed=self.toothed).build(),
                flange_belt_h,
            )
        )

        sep = EXPLODE_SEPARATION if self.exploded else 0

        placed = []
        cursor_z = 0.0  # bottom face of the next part to place
        for part, h in stack:
            part.move(Location((0, 0, cursor_z)))
            placed.append(part)
            cursor_z += h + sep
        if self.exploded:
            idler_top_z = cursor_z - sep
            thread_tip_z = idler_top_z + SCREW_GAP
            screw_z = thread_tip_z + thread_len + self.shoulder_len
        else:
            # The shoulder seats on the joint at Z = 0. The gap under the
            # screw head is the shoulder length minus the stack height.
            screw_z = self.shoulder_len

        screw = Screw("SHOULDER", "M4", self.shoulder_len).build()
        screw.move(Location((0, 0, screw_z)))
        placed.append(screw)

        return Compound(label=self.compound_label, children=placed)
