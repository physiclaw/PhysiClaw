"""Chapters 10–18. Fit the rails, gantry, belts and stylus."""

from hardware.blender.animation.shots import ShotList
from hardware.blender.animation.timing import (
    BEAM_STAGE,
    BELT_ROUTE,
    GANTRY_IDLERS,
    IDLER_DROP,
    RAIL_TRANSFER,
    RAIL_X,
    UPPER_DELAY,
    X_RAIL_LIFT,
)


def add_to(shots: ShotList) -> None:
    view, wide = shots.view, shots.wide

    # 10. Y rails and carriages
    # Finish the pullback from the pulley, then keep the first hole in
    # view through both camera moves. Hold still while the pair is fitted.
    hole = (-RAIL_X, -559, 135)
    wide(18.96, 19.086, fit=19.074, anchor=hole)
    view(19.315, (-RAIL_X, -554, 135), 43, -52, 23, 19.95, anchor=hole)
    depart, arrive = RAIL_TRANSFER
    view(20.34, (0, -449, 135), 165, -57, 27, depart)
    view(arrive, (0, 0, 66), 376, -42, 37, 21.76)

    # 11. Gantry joints and crossbeam
    # Hold the same angle and scale on each carriage. Pan across only
    # after both diagonal pairs on the left have seated.
    left_joint = (-105, 14, 72)
    wide(21.99, 22.056, fit=22.19, anchor=left_joint)
    view(22.185, (-100, 14, 89), 108, -27, 43, 22.542, anchor=left_joint)
    view(22.739, (100, 14, 89), 108, -27, 43, 23.029, anchor=(105, 14, 72))

    # Keep both ends of the slot visible. Show the entire path under the
    # front frame, then look down between the joints before the beam lifts.
    view(23.255, (6, -220, 16), 151, -12, 24, 23.82, anchor=BEAM_STAGE)
    view(23.945, (0, -105, 40), 236, -6, 26, 24.14, anchor=(0, 18.5, 11))
    view(24.258, (0, 16, 61), 161, -3, 48, 24.892, anchor=(0, 18.5, 75))

    # 12. X rail and travel check
    # Keep both rails in view through the full stroke and return.
    rail = (0, 18.5, 75 + X_RAIL_LIFT)
    wide(25.005, 25.98, anchor=rail)

    # Show both faces of the short rail while the first pair goes on.
    # Frame the slot before lowering the rail, then hold for the X check.
    view(26.083, rail, 96, -14, 23, 26.542, anchor=rail)
    view(26.672, (0, 18.5, 119), 170, -9, 31, 27.443, anchor=(0, 18.5, 78))

    # 13. Gantry idlers
    # Keep the whole beam in view until it returns to centre. Then approach
    # the left joint from outside, leaving room for the incoming nut.
    first_pocket = (-105, 27, 75.15)
    wide(27.572, 27.998, anchor=first_pocket)

    # Each nut gets a view into its pocket, then a higher view along
    # the same bore. Hold there until the shoulder screw is seated.
    pocket_angles = {
        158: (-105, 23, -133, -104),
        162: (-92.1, 10.1, -4, -6),
        166: (105, 23, 130, 104),
        171: (92.1, 10.1, 4, 6),
    }
    for t, nut, first, entry in GANTRY_IDLERS:
        x, y, pocket_yaw, wheel_yaw = pocket_angles[nut]
        raised = nut - first == 4
        pocket = (x + entry[0] / 2, y + entry[1] / 2, 75.6)
        if nut == 158:
            pocket = first_pocket
        view(t - 0.021, pocket, 27, pocket_yaw, 16, t + 0.072, anchor=(x, y, 80))
        end = t + (0.352 if raised else 0.302)
        view(
            t + IDLER_DROP - 0.014,
            (x, y, 104 if raised else 99),
            63 if raised else 53,
            wheel_yaw,
            42,
            end,
            anchor=(x, y, 88),
        )
    # Keep both ends of the crossbeam visible when changing sides.
    view(28.975, (0, 17, 86), 210, 60, 51, anchor=(105, 27, 75))
    # Compare all four wheels before pulling back for the belt path.
    view(29.940, (0, 16, 83), 156, 0, 41, 30.018, anchor=(0, 16, 83))

    # 14–15. Belt routing, clamp and tension
    # Settle on each idler before the next feed. On B's final straight
    # run, follow the free end all the way back to the carriage.
    for i, (start, end, _, _, _, center, height, az, el) in enumerate(BELT_ROUTE):
        a, b = start - 0.012, end + 0.012
        view(a, center, height, az, el, b)
        # Belt B follows the mirrored path 9 mm above belt A.
        x, y, z = center
        if i == len(BELT_ROUTE) - 1:
            b = end
        view(a + UPPER_DELAY, (-x, y, z + 9), height, -az, el, b + UPPER_DELAY)
    view(30.958, (20, 17, 85), 89, 14, 50, 31.036)

    # Watch the clamp turn upside down, then look into both open slots.
    # Pull back enough to see the belt untwist as the clamp turns back.
    view(31.108, (0, 17, 101), 79, -6, 49, 31.46)
    view(31.56, (0, 16, 112), 36, 0, 84, 31.85)
    view(31.91, (0, 17, 101), 79, -12, 48, 32.137)
    view(32.284, (0, 17, 105), 71, -14, 50, 33.05)

    # Lock both upper ends, then frame both motors together for tensioning.
    view(33.993, (-20, 17, 94), 89, -14, 50, 34.036)
    view(34.083, (0, 17, 96), 36, 0, 82, 34.188, anchor=(0, 17, 96))
    # Keep the clamp in sight until the motors enter the frame.
    view(34.209, (0, 65, 84), 146, 0, 78)
    # Hold through tensioning, then ease closer as the four sockets turn.
    motors = (0, 153, 80)
    view(34.228, motors, 114, 0, 78, 34.29, anchor=motors)
    view(34.96, (0, 154, 81), 84, 0, 78, 34.991, anchor=motors)

    # 16–17. Stylus and solenoid leads
    wide(35.253, 36.015, fit=35.52, anchor=(0, -358, 194))

    # Show the whole solenoid on the way to the threaded end. Stay on
    # the shaft as the nut comes off and the fabric tip takes its place.
    view(36.113, (-4, -358, 194), 90, -32, 7, anchor=(0, -358, 167))
    view(36.191, (0, -358.5, 161), 41, -32, 6, 36.65)
    # Keep the staggered joints clear of the return spring. Hold both
    # leads in the close-up through the second sleeve.
    view(36.816, (-6, -358, 194), 89, -42, 7)
    view(36.988, (-10, -358, 206), 66, -43, 7, 37.138)
    view(37.228, (-13, -358.5, 213), 43, -43, 7, 37.965)
    # Seat the solenoid, then look into the left inlet. Pause the feed
    # just through the opening while the camera travels around the edge.
    view(38.049, (0, -342, 198), 101, 1, 3, 38.089)
    view(38.145, (-5, -361, 194), 84, -54, 8, 38.225)
    view(38.27, (-10, -355, 177), 34, -45, 6, 38.371)
    view(38.505, (-3, -342, 198), 77, -156, 12, 38.654, anchor=(6, -351, 190.5))
    # Follow the seam around to the right. Show the contact first, then
    # the full path down to the second inlet and up the rear of the plate.
    view(38.802, (8, -352, 188.6), 16, 68, 7, 38.875)
    view(38.929, (11, -352, 180), 32, 59, 5, 39.078)
    view(39.19, (2, -342, 198), 77, 149, 11, 39.339)
    # Keep both rows of mounting holes visible for the two screws.
    view(39.403, (0, -339, 191), 53, 144, 8, 39.922, anchor=(0, -349, 191))
    # Show the completed ground connection on the right before pulling back.
    view(39.940, (3, -346, 191), 53, 66, 6, 39.947, anchor=(0, -346, 191))

    # 18. Stylus installation
    # Start on the near side of the clamp. See both flat pockets above
    # the belts and the upright pocket below, then mirror the view.
    wide(39.966, 40.031, anchor=(20, 16, 90))
    view(40.166, (25, 16, 90), 37, 65, 31, 40.398, anchor=(0, 16, 90))
    view(40.515, (-25, 16, 90), 37, -65, 31, 40.747, anchor=(-20, 16, 90))
    # Stay on the clamp as the complete stylus comes in and seats.
    view(40.823, (0, 6, 112), 164, -55, 24, 41.019, anchor=(0, 14, 98))
    view(41.088, (0, 14, 106), 56, -19, 57, 41.452)
    view(41.532, (0, -4, 85), 50, -16, 23, 41.751, anchor=(0, 2, 89))
