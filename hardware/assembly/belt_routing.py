"""CoreXY belt routes derived from frame, pulley and carriage dimensions.

Motor B mirrors motor A's route on the upper set of idlers. Both belts
use the same clamp origin as the assembly procedures.
"""

import math

from build123d import MM

from hardware.assembly.procedures import frame_10_extrusion_tnut as frame
from hardware.assembly.procedures.linear_11_y import SLIDER_CENTER_Z
from hardware.assembly.procedures.linear_40_idler_lj1 import WASHER_SPEC
from hardware.assembly.procedures.motor_10_bracket import MO10Bracket
from hardware.assembly.procedures.motor_30_pulley import LEFT_PULLEY_GAP
from hardware.parts.custom import belt_clamp as clamp
from hardware.parts.custom import idler_mount_front as front_idler
from hardware.parts.custom import idler_mount_motor as motor_idler
from hardware.parts.custom import xy_joint_left as joint
from hardware.parts.standard import bracket, mgn9h, pulley, ring
from hardware.parts.standard.belt import _expand_wraps, belt_thickness, wrap_r
from hardware.parts.standard.extrusion import cb_end_offset

type _Point = tuple[float, float, float]
type _Waypoint = tuple[_Point, float | None]

# The Y slider carries the joint, whose large countersink fixes the X
# beam height. The X slider adds a second block height toward world -Y.
_JOINT_ORIGIN_Z = SLIDER_CENTER_Z + joint.csk_center_y
SLIDER_MOUNT_X = 0
SLIDER_MOUNT_Y = -frame.EXT_THICKNESS - 2 * mgn9h.block_top_z
SLIDER_MOUNT_Z = _JOINT_ORIGIN_Z - joint.big_csk_y

# Share the mounted clamp's origin with the belt folds and solenoid bracket.
CLAMP_ORIGIN_X = SLIDER_MOUNT_X - clamp.length / 2
CLAMP_ORIGIN_Y = SLIDER_MOUNT_Y - clamp.thickness / 2
CLAMP_ORIGIN_Z = SLIDER_MOUNT_Z - (clamp.slot1_center_y + clamp.slot2_center_y) / 2

# Center each belt in its clamp pocket, which is offset from the idler plane.
_LOWER_BELT_Y = SLIDER_MOUNT_Y - clamp.belt_pocket_bottom_depth / 2
_UPPER_BELT_Y = SLIDER_MOUNT_Y - clamp.thickness + clamp.belt_pocket_top_depth / 2
_WASHER_HEIGHT = ring.SPECS[WASHER_SPEC]["height"]
_IDLER_SPACING = pulley.flange_belt_h + _WASHER_HEIGHT

_RETURN_TAIL_LENGTH = 15.8 * MM
_ILLUSTRATION_TAIL_GAP = 0.2 * MM
_CENTER_CLEARANCE = 0.1 * MM
_LEAD_RADIUS = 0.8 * MM


def _motor_a_pulley() -> _Point:
    """Belt-band center through motor_10_bracket → motor_11_frame → motor_30_pulley."""
    first_tnut_x = -frame.SHORT_LENGTH / 2 + frame.SHORT_TOP_END_GAP
    pulley_x = first_tnut_x + frame.SHORT_TOP_INNER_GAP / 2
    bracket_dx = bracket.motor_plate_length / 2 - bracket.motor_shaft_x_offset
    mounting_hole_x = (
        bracket_dx + bracket.motor_plate_length / 2 - bracket.motor_m5_x_inset
    )
    pulley_z = (frame.LONG_LENGTH - cb_end_offset) - mounting_hole_x

    spacer_height = ring.SPECS[MO10Bracket.RING_SPEC]["height"] * MO10Bracket.RING_COUNT
    pulley_plane_y = -frame.EXT_THICKNESS - spacer_height - bracket.motor_plate_thick
    band_center = pulley.hub_height + pulley.flange_belt_h / 2
    pulley_y = pulley_plane_y - LEFT_PULLEY_GAP - band_center
    return pulley_x, pulley_y, pulley_z


def _motor_a_centers() -> list[_Point]:
    """Pulley centers in travel order from the left clamp pocket to the right."""
    half_width = (frame.SHORT_LENGTH + frame.EXT_THICKNESS) / 2
    band_offset = _WASHER_HEIGHT + pulley.flange_belt_h / 2
    lower_y = -frame.EXT_THICKNESS - motor_idler.thickness - band_offset

    # The mirrored joints use opposite X directions for the two carriage idlers.
    joint_x = half_width + joint.csk_center_x
    joint_y = -frame.EXT_THICKNESS - mgn9h.block_top_z - joint.thickness - band_offset
    left_idler = (
        -joint_x + joint.extra_hole2_x,
        joint_y,
        _JOINT_ORIGIN_Z - joint.extra_hole2_y,
    )
    right_idler = (
        joint_x - joint.extra_hole_x,
        joint_y,
        _JOINT_ORIGIN_Z - joint.extra_hole_y,
    )

    # LU native +X points down world Z; RU reverses it. Only the columns
    # traversed by motor A are needed; motor B mirrors this ordered route.
    motor_block_z = frame.LONG_LENGTH - frame.LONG_TOP_GAP
    lu_down1 = (-half_width, lower_y, motor_block_z + motor_idler.outer_hole_offset)
    lu_down2 = (-half_width, lower_y, motor_block_z - motor_idler.outer_hole_offset)
    ru_down2 = (half_width, lower_y, motor_block_z + motor_idler.outer_hole_offset)
    front_block_z = frame.LONG_BOT_GAP - front_idler.slot_center_y
    ld = (-half_width, lower_y, front_block_z + front_idler.top_hole_y)
    return [
        left_idler,
        ld,
        lu_down2,
        _motor_a_pulley(),
        lu_down1,
        ru_down2,
        right_idler,
    ]


def _clamp_end(side: int, belt_y: float, *, tail_gap: float | None) -> list[_Waypoint]:
    """Trace the belt from the free tip around the post to the working run.

    The installed belt overlaps itself in the side slot to represent the
    interlocking teeth. For illustrations, ``tail_gap`` separates the edges.
    """
    slot_y = clamp.slot2_center_y - clamp.side_slot_from_slot2 - clamp.side_slot_w / 2
    entry_y = slot_y + belt_thickness / 4
    tail_y = slot_y - belt_thickness / 4
    if tail_gap is not None:
        tail_y = entry_y - belt_thickness - tail_gap
    pocket_y = (clamp.belt_pocket_vertices[2][1] + clamp.belt_pocket_vertices[5][1]) / 2
    radius = (pocket_y - tail_y) / 2
    center_y = (pocket_y + tail_y) / 2
    # Leave 0.1 mm to the mirror plane on each side of the central gap.
    center_x = clamp.length / 2 - radius - belt_thickness / 2 - _CENTER_CLEARANCE
    points = [(center_x - _RETURN_TAIL_LENGTH, tail_y)]
    for step in range(19):
        angle = math.radians(-90 + step * 10)
        points.append(
            (center_x + radius * math.cos(angle), center_y + radius * math.sin(angle))
        )
    # Round the two 45-degree joins into the diagonal channel (y=x).
    # Sharp butt-ended segments leave visible notches on the outside corner.
    lead_radius = _LEAD_RADIUS
    tangent = lead_radius * math.tan(math.pi / 8)
    for cx, cy, start, sweep in (
        (pocket_y + tangent, pocket_y - lead_radius, 90, 45),
        (entry_y - tangent, entry_y + lead_radius, -45, -45),
    ):
        for step in range(7):
            angle = math.radians(start + sweep * step / 6)
            points.append(
                (cx + lead_radius * math.cos(angle), cy + lead_radius * math.sin(angle))
            )
    points.append((-clamp.length / 2, entry_y))
    return [
        ((side * (clamp.length / 2 - x), belt_y, CLAMP_ORIGIN_Z + y), None)
        for x, y in points
    ]


def motor_path(
    motor: str, *, include_clamp: bool = True, illustrate_clamp: bool = False
) -> list[_Waypoint]:
    """Return a fresh motor-A or motor-B route in world coordinates.

    Each waypoint pairs a position with a wrap radius. A radius of None
    marks a point on the path. Set ``include_clamp=False`` to keep only the
    working run between the clamp entries. For the manual, ``illustrate_clamp``
    opens the return gaps and straightens the entries.
    """
    if motor not in ("A", "B"):
        raise ValueError(f"Belt motor must be 'A' or 'B', got {motor!r}")
    centers = _motor_a_centers()
    if motor == "A":
        side, belt_y = -1, _LOWER_BELT_Y
    else:
        side, belt_y = 1, _UPPER_BELT_Y
        centers = [(-x, y - _IDLER_SPACING, z) for x, y, z in centers]

    # Keep the illustration in one plane to avoid a crease at each clamp entry.
    middle: list[_Waypoint] = [
        ((x, belt_y if illustrate_clamp else y, z), wrap_r) for x, y, z in centers
    ]
    gap = _ILLUSTRATION_TAIL_GAP if illustrate_clamp else None
    # Both ends start at a free tip. Reverse the second to continue the route.
    start = _clamp_end(side, belt_y, tail_gap=gap)
    finish = _clamp_end(-side, belt_y, tail_gap=gap)
    if not include_clamp:
        return [start[-1], *middle, finish[-1]]
    if illustrate_clamp:
        working = _expand_wraps([start[-1], *middle, finish[-1]])
        start = _align_clamp_entry(start, working[1])
        finish = _align_clamp_entry(finish, working[-2])
    return [*start, *middle, *reversed(finish)]


def _align_clamp_entry(end: list[_Waypoint], tangent: _Point) -> list[_Waypoint]:
    """Rotate an entire clamp end about its entry, preserving tail gap/length."""
    x0, _, z0 = end[-1][0]
    x1, _, z1 = end[-2][0]
    angle = math.atan2(tangent[2] - z0, tangent[0] - x0) - math.atan2(z0 - z1, x0 - x1)
    cosine, sine = math.cos(angle), math.sin(angle)
    aligned = []
    for (x, y, z), radius in end:
        dx, dz = x - x0, z - z0
        point = (x0 + dx * cosine - dz * sine, y, z0 + dx * sine + dz * cosine)
        aligned.append((point, radius))
    return aligned
