"""Chapters 02–09. Assemble the frame, idlers, motors and pulleys."""

from hardware.blender.animation.corners import FLIP, FOOT, PLATE, RETURN, at
from hardware.blender.animation.shots import ShotList, Vector


def add_to(shots: ShotList, manual_angles: Vector) -> None:
    view, wide = shots.view, shots.wide

    # 02. Frame rails and slide-in T-nuts
    # Look along the slot to see the T-nut shoulders. Keep the entry point in
    # sight on the way in and out, holding still for each nut's travel.
    slot = (-170, -172.5, 59)
    wide(2, 2.041, anchor=slot)
    view(2.19, (-170, -171, 58.5), 36, -39, 23, 2.393, anchor=slot)
    wide(2.553, 2.785, fit=2.704, anchor=(0, 162.5, 62))
    view(2.875, (0, 143, 50), 214, 0, 58, 3.165, anchor=(0, 162.5, 62))
    # Show all four corners closing together before moving in for the screws.
    beam_end = (-115, 162.5, 42)
    wide(3.225, 3.295, fit=3.225, anchor=beam_end)
    view(3.41, (-129, 160, 42), 66, -52, 21, 3.555, anchor=beam_end)
    # Use the manual's direction reference for the counterclockwise screw
    # sequence, then return to the common overview before the chapter cut.
    az, el, roll = manual_angles
    view(3.624, (0, 0, 42), 389, az, el, 3.713, roll=roll)

    # 03. Corner plates and feet
    wide(3.767, at(10), fit=at(17), anchor=PLATE)
    # Come down to the left of the frame. Look underneath only after
    # showing the screws going into the two holes from the other side.
    view(at(52), (*PLATE[:2], 111), 44, -17, 33, at(107), anchor=PLATE)
    view(at(138), (*PLATE[:2], 95), 42, 12, -18, at(186), anchor=PLATE)
    view(at(206), (*PLATE[:2], 99), 33, -6, -46, at(232), anchor=PLATE)
    view(at(280), (-42, 0, 50), 357, -13, 44, at(300), anchor=(-95, 162.5, 78))
    plate_slot = (-95, 162.5, 64)
    view(at(335), (-95, 162.5, 74), 62, -19, 12, at(350), anchor=plate_slot)
    view(at(372), (-95, 162.5, 61), 49, -21, 39, at(399), anchor=plate_slot)
    view(at(444), (0, 0, 50), 350, -16, 38, at(FLIP[0]))
    # Give the frame room to swing around its long axis. Keep the same
    # screen direction for the motor end, even when the feet face us.
    view(at(550), (0, 0, 43), 464, -13, 41)
    view(at(FLIP[1]), (0, 0, 42), 365, -13, 44, at(588), anchor=FOOT)
    view(at(629), (*FOOT[:2], -55), 64, -7, 31, at(646), anchor=FOOT)
    view(at(689), FOOT, 34, -7, 68, at(696), anchor=FOOT)
    view(at(737), (*FOOT[:2], -32), 55, -8, -16, at(763), anchor=FOOT)
    view(at(805), (56, 0, 35), 365, -13, 44, at(817), anchor=(105, -162.5, 3))
    view(at(851), (105, -162.5, 5), 74, -24, 20, at(859), anchor=(105, -162.5, 12))
    view(at(886), (105, -162.5, 12), 64, -18, 71, at(894), anchor=(105, -162.5, 11))
    view(at(928), (0, 0, 26), 368, -16, 40, at(RETURN[0]))
    view(at(1024), (0, 0, 32), 465, -20, 36)

    # 04–05. Rear idlers
    wide(at(RETURN[1]), 6.086, fit=6.059, anchor=(-295, 130, 194))
    # Approach each rear pocket from above, then lower the view to the side openings.
    for side, top, tilt, lower, shim in (
        (-1, 6.23, 6.528, 6.63, 6.905),
        (1, 9.18, 9.288, 9.318, 9.414),
    ):
        x = side * 295
        view(top, (x, 130, 204), 66, side * 41, 49, tilt, anchor=(x, 130, 194))
        view(lower, (x, 130, 197), 54, side * 61, 22, shim, anchor=(x, 139, 202))
    # Settle on the first shim, then make room for the long shoulder screw.
    view(6.992, (-295, 133, 212), 69, -67, 18, 7.1)
    view(7.33, (-295, 133, 226), 97, -68, 18, 7.46)
    view(7.592, (-295, 128, 221), 85, -67, 19, 7.834)
    view(9.44, (295, 133, 206), 69, 67, 18, 9.493)
    view(9.623, (295, 133, 223), 104, 68, 18, 9.677)
    view(9.715, (295, 128, 220), 93, 67, 19, 9.904)
    # Frame the staged block together with the destination, then follow
    # the final vertical seating. Keep the two screw entrances separated.
    for side, t in [(-1, 8), (1, 10)]:
        x = side * 105
        wide(t + 0.031, t + 0.123, anchor=(x, 130, 73))
        view(t + 0.335, (x, 134, 139), 207, side * 46, 32)
        # Look across the edge of the loose bracket so both screw tips
        # and the T-nut stay visible, then follow it onto the rail.
        screw = (side * 115, 131, 68)
        view(t + 0.451, (x, 143, 79), 91, side * 44, 43, t + 0.47, anchor=screw)
        view(t + 0.552, (side * 151, 130.5, 66), 67, side * 14, 12, t + 0.785)
        bracket = (side * 124, 131, 67)
        view(t + 0.867, bracket, 94, side * 54, 17, t + 0.918, anchor=(x, 131, 70))
    # Aim past the right block so it clears the top before the rail leaves.
    wide(8.994, 9.043, anchor=(355, 130, 194))

    # 06. Front idlers
    wide(10.99, 11.043)
    # Keep the slot and the side pocket in one three-quarter view for
    # the screw and square nut. Widen only for the shoulder screw.
    for side, start in [(-1, 11.172), (1, 11.70)]:
        view(start, (side * 56, -470, 108), 66, side * 48, 32, start + 0.154)
    view(11.378, (-56, -471, 122), 82, -26, 32, 11.432)
    view(11.952, (56, -471, 130), 101, 24, 32, 12.01)
    # Follow each block to its corner and show the gap to the plate.
    for side, depart, arrive, seat, hold in [
        (-1, 11.48, 11.55, 11.60, 11.625),
        (1, 12.153, 12.285, 12.376, None),
    ]:
        view(depart, (side * 80, -310, 95), 268, side * 14, 32)
        view(arrive, (side * 105, -144, 102), 116, side * 24, 36)
        corner = (side * 105, -147, 79)
        view(
            seat, corner, 73, side * 25, 45, hold, anchor=corner if side == 1 else None
        )
    view(11.661, (0, -310, 95), 254, 0, 34)
    # Show the spacer and wheel in profile before following the spin out
    # to the full frame. Settle on the overview just before the motor cut.
    wheel = (105, -137.5, 93.75)
    view(12.575, (105, -140, 88), 46, 32, 23, 12.645, anchor=wheel)
    wide(12.894, 13.02)

    # 07–08. Motor mounts
    wide(14.92, 15.02)
    # Mirror the motor shots. Motor B sits 4 mm higher on its spacers.
    for side, t, dz in [(-1, 13, 0), (1, 15, 4)]:
        # Show the outward connector, then look down on all four screws.
        x = side * 100
        view(t + 0.127, (side * 90, 238, 130 + dz), 282, side * 38, 38)
        view(t + 0.205, (x, 299, 165 + dz), 109, side * 62, 21, t + 0.327)
        view(t + 0.417, (x, 298, 164 + dz), 90, side * 12, 47, t + 0.996)
        # Seat the spacers over the two nuts, then follow the motor down.
        x = side * 52
        view(t + 1.053, (side * 75, 222, 125 + dz), 223, side * 35, 37)
        view(t + 1.119, (x, 162, 78 + dz / 2), 73, side * 30, 39, t + 1.324)
        view(t + 1.39, (side * 75, 222, 125 + dz), 270, side * 35, 37)
        view(t + 1.51, (x, 145, 114 + dz), 183, side * 36, 27)
    view(14.65, (-52, 141, 70), 119, -36, 44, 14.875)
    # Hold each mount until the last screw seats, then settle before the cut.
    view(16.65, (51, 143, 71), 119, 30, 42, 16.875, anchor=(51, 153, 69))

    # 09. Drive pulleys
    wide(16.98, 17.07, fit=17.2)
    # Follow the left pulley down, keeping both set screws in view.
    view(17.17, (-52, 130, 99), 78, 48, 22, 17.23)
    view(17.35, (-50, 129, 81), 35, 61, 13, 17.475)
    view(17.565, (-50, 129, 81), 35, 26, 13, 17.686)
    view(17.75, (0, 130, 92), 112, -3, 31)
    view(17.81, (52, 130, 106), 78, -44, 22, 17.87)
    # Stay close on Motor B's gap while circling to the far set screw.
    view(17.96, (52, 130, 88), 35, -38, 12, 17.996)
    view(18.34, (50, 132, 89), 35, -119, 13, 18.44)
    view(18.53, (50, 132, 89), 35, -154, 13, 18.637)
    # Pull straight through the last pulley view into the rail shot.
    view(18.788, (51, 133, 87), 53, -116, 29, anchor=(52, 130, 85))
