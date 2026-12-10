"""Route the PTFE stiffener from the frame-mounted holder to the carriage clamp.

The solenoid wire wraps around the outside of the tube. The modeled curve
starts at the holder's socket mouth and ends at the clamp's blind hole.
Their installed positions and bore directions define the arch.
"""

from build123d import Compound, Location, Vector

from hardware.assembly.base import ASSEMBLED_CAM0, BaseAssembly
from hardware.assembly.procedures.board_32_tube_holder import (
    TUBE_HOLDER_PLACEMENT,
    BO32TubeHolder,
)
from hardware.assembly.projection import MAIN_FRAME_VIEW
from hardware.parts.custom import belt_clamp as BC
from hardware.parts.custom import tube_holder as TH
from hardware.parts.standard.teflon import Teflon

TUBE_OD = 4  # mm — OD4 PTFE (plugs the 4 mm sockets)
TUBE_ID = 2  # mm
TANGENT_SCALAR = 2.0  # Bézier-handle length — full enough for the ∩ apex to sweep
EXPLODE = 40  # mm — exploded: tube lifted off along +Z

# Socket mouth + boss axis in the TubeHolder native frame (placed by board_32).
_SOCKET_NATIVE = TH.socket_mouth
_sx, _sy, _sz = TH.socket_mouth
_ax, _ay, _az = TH.socket_axis
_SOCKET_BACK = (_sx - _ax, _sy - _ay, _sz - _az)


def _world_point(location: Location, point: tuple[float, float, float]) -> Vector:
    return (location * Location(point)).position


def _world_direction(
    location: Location,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
) -> Vector:
    """World direction from native point ``start`` to native point ``end``."""
    return (_world_point(location, end) - _world_point(location, start)).normalized()


class BO40Teflon(BaseAssembly):
    camera = MAIN_FRAME_VIEW
    views = [ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        base = BO32TubeHolder(exploded=False).build()

        # End A: socket mouth — tube leaves UP along the boss axis.
        p1 = _world_point(TUBE_HOLDER_PLACEMENT, _SOCKET_NATIVE)
        d1 = _world_direction(TUBE_HOLDER_PLACEMENT, _SOCKET_BACK, _SOCKET_NATIVE)

        # End B: BeltClamp blind-hole mouth on the carriage (opens upward). The
        # tube arcs over and drops DOWN into it, so it arrives heading into the
        # clamp; the opposing end tangents make Teflon raise the ∩ apex between.
        clamp = next((leaf for leaf in base.leaves if leaf.label == "BeltClamp"), None)
        if clamp is None:
            raise ValueError("Teflon route requires a BeltClamp in the base assembly")
        clamp_location = clamp.global_location
        hole_mouth = (BC.length / 2, BC.tube_hole_y, BC.thickness / 2)
        hole_in = (BC.length / 2, BC.tube_hole_y, BC.thickness / 2 - 1)
        p2 = _world_point(clamp_location, hole_mouth)
        d2 = _world_direction(clamp_location, hole_mouth, hole_in)  # into the clamp

        tube = Teflon(
            point1=tuple(p1),
            direction1=tuple(d1),
            point2=tuple(p2),
            direction2=tuple(d2),  # drop down into the clamp
            od=TUBE_OD,
            id=TUBE_ID,
            tangent_scalars=(TANGENT_SCALAR, TANGENT_SCALAR),
        ).build()
        if self.exploded:
            tube.move(Location((0, 0, EXPLODE)))

        return Compound(label="board_40_teflon", children=[base, tube])
