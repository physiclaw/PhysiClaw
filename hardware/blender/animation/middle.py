"""Workbench views and part movements for the rails, belts and stylus."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Vector = tuple[float, float, float]

# Carry both rails and the camera from the workbench to the frame together.
RAIL_TRANSFER = (20.53, 21.05)
RAIL_X = 38
BEAM_STAGE = (0, -248, 11)
X_RAIL_LIFT = 109

# Follow the manual, rear then front at each joint, starting on the left.
# Each entry gives the reveal time, nut, first ring and nut approach.
GANTRY_IDLERS = (
    (28.125, 158, 154, (0, 23, 0)),
    (28.550, 162, 159, (13, -13, 0)),
    (29.125, 166, 163, (0, 23, 0)),
    (29.500, 171, 167, (-13, -13, 0)),
)
IDLER_DROP = 0.127

# Belt shots, in routing order. Each row gives the feed interval,
# path fractions at the start and end of the wrap and the outgoing tip,
# then the view centre, height, azimuth and elevation. Fractions exclude
# the two unthreaded tails and use the loose motor positions.
UPPER_DELAY = 3
RETURN_END = 31.012
MOTOR_A_VIEW = ((-74, 136, 86), 57, 16, 36)
BELT_ROUTE = (
    (30.092, 30.147, 0.0655, 0.0753, 0.109, (-62, 4, 85), 68, 24, 43),
    (30.215, 30.281, 0.2087, 0.2285, 0.343, (-104, -74, 84), 101, 39, 33),
    (30.363, 30.420, 0.4599, 0.4698, 0.486, (-103, 63, 84), 100, 35, 35),
    # Overlap the two feeds so the belt keeps moving between the pulley
    # and the rear idler while both are in the same shot.
    (30.493, 30.574, 0.5175, 0.5377, 0.560, *MOTOR_A_VIEW),
    (30.550, 30.648, 0.5854, 0.6054, 0.664, *MOTOR_A_VIEW),
    (30.731, 30.787, 0.7953, 0.8049, 0.853, (34, 124, 84), 113, 24, 36),
    (30.855, 30.901, 0.9131, 0.9228, 0.950, (95, 46, 84), 84, 42, 43),
)

# Tighten left to right once both motors have taken up the slack.
MOUNT_TURNS = ((227, 34.375), (226, 34.525), (237, 34.709), (236, 34.859))
TURN_DURATION = 0.079


def shots(
    k: Callable[..., None],
    wide: Callable[..., None],
    anchors: dict[float, Vector],
) -> None:
    # Finish the pullback from the pulley, then keep the first hole in
    # view through both camera moves. Hold still while the pair is fitted.
    wide(19.062, 19.086, -20, 41, 1.115)
    k(19.315, (-RAIL_X, -554, 135), 43, -52, 23, 19.95)
    anchors[19.086] = anchors[19.95] = (-RAIL_X, -559, 135)
    depart, arrive = RAIL_TRANSFER
    k(20.34, (0, -449, 135), 165, -57, 27, depart)
    k(arrive, (0, 0, 66), 376, -42, 37, 21.76)
    # Match the approach to the wide view at the start of the gantry chapter.
    k(22.0, (-6, -10, 41), 349, -14.5, 44.3)

    # Hold the same angle and scale on each carriage. Pan across only
    # after both diagonal pairs on the left have seated.
    wide(22.009, 22.056, -13, 45, 1.12, 22.19)
    k(22.185, (-100, 14, 89), 108, -27, 43, 22.555)
    k(22.73, (100, 14, 89), 108, -27, 43, 23.054)
    anchors[22.056] = anchors[22.555] = (-105, 14, 72)
    anchors[23.054] = (105, 14, 72)

    # Keep both ends of the slot visible. Show the entire path under the
    # front frame, then look down between the joints before the beam lifts.
    k(23.248, (6, -220, 16), 151, -12, 24, 23.82)
    k(23.945, (0, -105, 40), 236, -6, 26, 24.14)
    anchors[23.82] = BEAM_STAGE
    k(24.258, (0, 16, 61), 161, -3, 48, 24.892)
    anchors[24.14] = (0, 18.5, 11)
    anchors[24.892] = (0, 18.5, 75)

    # Keep both rails in view through the full stroke and return. Leave
    # room for camera smoothing before the next chapter approaches the X rail.
    wide(25.005, 25.98, -11, 55, 1.08)

    # Show both faces of the short rail while the first pair goes on.
    # Frame the slot before lowering the rail, then hold for the X check.
    rail = (0, 18.5, 75 + X_RAIL_LIFT)
    k(26.083, rail, 96, -14, 23, 26.542)
    k(26.672, (0, 18.5, 119), 170, -9, 31, 27.443)
    anchors[25.98] = anchors[26.542] = rail
    anchors[27.443] = (0, 18.5, 78)

    # Keep the whole beam in view until it returns to centre.
    wide(27.572, 27.998, -11, 55, 1.08)
    # Approach the left joint from outside the extrusion. Keep the opening
    # itself in the centre, with room on the left for the incoming nut.
    first_pocket = (-105, 27, 75.15)
    anchors[27.998] = first_pocket

    # Each nut gets a view into its pocket, then a higher view along
    # the same bore. Hold there until the shoulder screw is seated.
    views = {
        158: (-105, 23, -133, -104),
        162: (-92.1, 10.1, -4, -6),
        166: (105, 23, 130, 104),
        171: (92.1, 10.1, 4, 6),
    }
    for t, nut, first, entry in GANTRY_IDLERS:
        x, y, pocket_yaw, wheel_yaw = views[nut]
        raised = nut - first == 4
        pocket = (x + entry[0] / 2, y + entry[1] / 2, 75.6)
        if nut == 158:
            pocket = first_pocket
        k(t - 0.021, pocket, 27, pocket_yaw, 16, t + 0.072)
        anchors[t + 0.072] = (x, y, 80)
        end = t + (0.352 if raised else 0.302)
        k(
            t + IDLER_DROP - 0.014,
            (x, y, 104 if raised else 99),
            63 if raised else 53,
            wheel_yaw,
            42,
            end,
        )
        anchors[end] = (x, y, 88)
    # Keep both ends of the crossbeam visible when changing sides.
    k(28.975, (0, 17, 86), 210, 60, 51)
    anchors[28.975] = (105, 27, 75)
    # Compare all four wheels before pulling back for the belt path.
    k(29.940, (0, 16, 83), 156, 0, 41, 30.018)
    anchors[30.018] = (0, 16, 83)

    # Settle on each idler before the next feed. On B's final straight
    # run, follow the free end all the way back to the carriage.
    for i, (start, end, _, _, _, center, height, az, el) in enumerate(BELT_ROUTE):
        a, b = start - 0.012, end + 0.012
        k(a, center, height, az, el, b)
        # Belt B follows the mirrored path 9 mm above belt A.
        x, y, z = center
        if i == len(BELT_ROUTE) - 1:
            b = end
        k(a + UPPER_DELAY, (-x, y, z + 9), height, -az, el, b + UPPER_DELAY)
    k(30.958, (20, 17, 85), 89, 14, 50, 31.036)

    # Watch the clamp turn upside down, then look into both open slots.
    # Pull back enough to see the belt untwist as the clamp turns back.
    k(31.108, (0, 17, 101), 79, -6, 49, 31.46)
    k(31.56, (0, 16, 112), 36, 0, 84, 31.85)
    k(31.91, (0, 17, 101), 79, -12, 48, 32.137)
    k(32.284, (0, 17, 105), 71, -14, 50, 33.05)

    # Lock both upper ends, then frame both motors together for tensioning.
    k(33.993, (-20, 17, 94), 89, -14, 50, 34.036)
    k(34.083, (0, 17, 96), 36, 0, 82, 34.188)
    # Keep the clamp in sight until the motors enter the frame.
    anchors[34.188] = (0, 17, 96)
    k(34.209, (0, 65, 84), 146, 0, 78)
    # Keep both pulleys and all four sockets in view through tightening.
    motors = (0, 153, 80)
    k(34.228, motors, 114, 0, 78, 34.991)
    anchors[34.991] = motors
    wide(35.253, 36.015, 9, 54, 1.1, 35.52)

    # Show the whole solenoid on the way to the threaded end. Stay on
    # the shaft as the nut comes off and the fabric tip takes its place.
    k(36.105, (-4, -358, 194), 90, -32, 7)
    k(36.191, (0, -358.5, 161), 41, -32, 6, 36.65)
    anchors[36.015] = (0, -358, 194)
    anchors[36.105] = (0, -358, 167)
    # Keep the staggered joints clear of the return spring. Hold both
    # leads in the close-up through the second sleeve.
    k(36.816, (-6, -358, 194), 89, -42, 7)
    k(36.988, (-10, -358, 206), 66, -43, 7, 37.138)
    k(37.228, (-13, -358.5, 213), 43, -43, 7, 37.884)
    # Seat the solenoid, then look into the left inlet. Pause the feed
    # just through the opening while the camera travels around the edge.
    k(38.049, (0, -342, 198), 101, 1, 3, 38.089)
    k(38.145, (-5, -361, 194), 84, -54, 8, 38.225)
    k(38.27, (-10, -355, 177), 34, -45, 6, 38.371)
    k(38.505, (-3, -342, 198), 77, -156, 12, 38.654)
    # Follow the seam around to the right. Show the contact first, then
    # the full path down to the second inlet and up the rear of the plate.
    anchors[38.654] = (6, -351, 190.5)
    k(38.802, (8, -352, 188.6), 16, 68, 7, 38.875)
    k(38.929, (11, -352, 180), 32, 59, 5, 39.078)
    k(39.19, (2, -342, 198), 77, 149, 11, 39.339)
    # Keep both rows of mounting holes visible for the two screws.
    k(39.403, (0, -339, 191), 53, 144, 8, 39.925)
    # Show the completed ground connection on the right before pulling back.
    anchors[39.925] = (0, -349, 191)
    k(39.939, (3, -346, 191), 53, 66, 6, 39.947)
    anchors[39.947] = (0, -346, 191)

    # Start on the near side of the clamp. See both flat pockets above
    # the belts and the upright pocket below, then mirror the view.
    wide(39.966, 40.031, 66, 38)
    k(40.166, (25, 16, 90), 37, 65, 31, 40.398)
    k(40.512, (-25, 16, 90), 37, -65, 31, 40.747)
    anchors[40.031] = (20, 16, 90)
    anchors[40.747] = (-20, 16, 90)
    # Stay on the clamp as the complete stylus comes in and seats.
    k(40.823, (0, 6, 112), 164, -55, 24, 41.019)
    anchors[41.019] = (0, 14, 98)
    k(41.088, (0, 14, 106), 56, -19, 57, 41.452)
    k(41.532, (0, -4, 85), 50, -16, 23, 41.751)
    anchors[41.751] = (0, 2, 89)


def ease(time: Array, a: float, b: float) -> Array:
    x = np.clip((time - a) / (b - a), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def belt_progress(time: Array, *, upper: bool = False) -> Array:
    """Advance on the straights and slow down around each wheel."""
    if upper:
        time = time - UPPER_DELAY
    progress = np.zeros_like(time)
    previous = 0.0
    for i, (start, end, entry, exit_, stop, *_) in enumerate(BELT_ROUTE):
        u = (time - start) / (end - start)
        approach, departure = entry - previous, stop - exit_
        # Reserve a third of the shot for turning, blending into both runs.
        turn = 0.68 * approach / (approach + departure)
        progress += approach * ease(u, 0, turn + 0.14)
        progress += (exit_ - entry) * ease(u, turn - 0.08, turn + 0.40)
        if upper and i == len(BELT_ROUTE) - 1:
            # Feed continuously through the pan to the left slot.
            leave = start + (turn + 0.18) * (end - start)
            return progress + (1 - exit_) * ease(time, leave, RETURN_END)
        progress += departure * ease(u, turn + 0.18, 1)
        previous = stop
    return progress + (1 - previous) * ease(time, 30.972, RETURN_END)


def adjust(time: Array, state: NDArray[np.float32]) -> None:
    """Time the local movements against the views without changing the installed poses."""

    for screw, start in MOUNT_TURNS:
        # Turn each screw clockwise while keeping its head seated.
        turn = ease(time, start, start + TURN_DURATION)
        state[:, screw, 6] = -np.pi / 3 * turn
        state[:, screw, 7] = np.where(turn > 0, 3, 0)
