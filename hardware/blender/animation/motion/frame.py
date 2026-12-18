"""Chapters 02–09. Assemble the frame, idlers and motor mounts."""

import numpy as np

from hardware.blender.animation.corners import FOOT, PLATE, at
from hardware.blender.animation.motion.tracks import Delta, Motion, Parts, Vector, group


def rails(motion: Motion) -> None:
    """02. Load the T-nuts and join the four rails."""
    # Slide the first nut under both lips in one continuous motion.
    motion.add([0, 3, 6, 11], 1)
    motion.add(2, 2.085, (0, -48, 0), 2.22, 2.374)
    # Continue clockwise from bottom left. Allow more time for the longer
    # approach at bottom right before loading the top crossbeam.
    for nut, dy, start, end in [
        (1, 61, 2.58, 2.635),
        (5, 61, 2.645, 2.700),
        (4, -96, 2.713, 2.776),
    ]:
        motion.add(nut, start - 0.065, (0, dy, 0), start, end)
    # Lay out both pairs at their actual 25 mm spacing. Feed the inner one
    # first at either end so no two nuts pass through each other.
    for nut, side, start, end in [
        (8, -1, 2.903, 2.969),
        (7, -1, 2.98, 3.034),
        (9, 1, 3.05, 3.101),
        (10, 1, 3.109, 3.16),
    ]:
        motion.add(nut, 2.82, (side * 77, 0, 0), start, end)

    # Close both long sides with the preloaded nuts still captive.
    for rail, side in [(0, -1), (3, 1)]:
        motion.move((rail, rail + 2), (side * 65, 0, 0), 3.332, 3.412)

    # Counterclockwise with the loaded crossbeam at the top. Show each pair
    # just before it slides in, keeping the sockets at a fixed orientation.
    for pair, side, start in [
        (12, -1, 3.458),
        (14, -1, 3.64),
        (16, 1, 3.665),
        (18, 1, 3.69),
    ]:
        reveal_at = 3.41 if pair == 12 else start - 0.016
        motion.add((pair, pair + 1), reveal_at, fade=0.04 if pair == 12 else 0.014)
        # Lead with the upper screw in the demonstration. The slight delay
        # leaves the lower shaft visible as the first head enters its recess.
        for i in (pair, pair + 1):
            a = start + (0.02 if i == 12 else 0)
            duration = 0.058 if pair == 12 else 0.022
            motion.move(i, (side * 44, 0, 0), a, a + duration)


def corners(motion: Motion) -> None:
    """03. Attach corner plates, flip the frame and fit the feet."""

    # Work beside the frame. Keep all the loose hardware attached during
    # the transfer, then approach each pair of slots along their normal.
    def reveal(ids: Parts, frame: int) -> None:
        for i in group(ids):
            motion.state[:, i, 4] = motion.ramp(at(frame), at(frame + 8))

    def carry(
        ids: tuple[int, int], stage: Vector, height: float, start: int, end: int
    ) -> None:
        origin = motion.bounds[ids[0]].mean(axis=0)
        x, y, z = np.array(stage) - origin
        motion.move(ids, (x, y, z - height), at(start), at(end))

    reveal(20, 9)
    for n in (0, 1):
        first = 62 + 25 * n
        reveal(23 + n, 40 + n * 10)
        motion.move(23 + n, 17, at(first), at(first + 24))
        first = 140 + 23 * n
        reveal(21 + n, first - 12)
        motion.move(21 + n, -13, at(first), at(first + 22))
        # Roll the two nuts into perpendicular alignment under the plate.
        motion.spin(21 + n, 3, at(207 + n * 9), at(222 + n * 9), (2 * n - 1) / 8)
    carry((20, 24), PLATE, 25, 275, 322)
    for j, start in [(20, 333), (25, 449), (35, 470), (30, 491)]:
        demo = j == 20
        if not demo:
            reveal((j, j + 4), start - 8)
        seated = start + (31 if demo else 15)
        motion.move((j, j + 4), 25, at(start), at(seated))
        for n in (0, 1):
            nut, bolt = j + 1 + n, j + 3 + n
            # Leave thread for the nut. Start the quarter turn only once
            # its narrow sides have entered the 6.2 mm slot mouth.
            motion.move(nut, -1.4, at(start), at(seated))
            a = seated + (4 + n * 15 if demo else 0)
            b = a + (14 if demo else 6)
            motion.spin(nut, 3, at(a), at(b), 0.25)
            motion.move(bolt, 1.7, at(a), at(b))

    # Frame inverted. The long rails still run up the screen, so our first
    # foot is now at lower left and the other three follow counterclockwise.
    reveal(49, 586)
    reveal(51, 617)
    motion.move(51, -37, at(642), at(694))
    reveal(50, 730)
    # Of the 8.3 mm of screw past the foot, leave 0.4 mm of tip visible
    # beyond the 3.3 mm nut so the loose fit reads in the close-up.
    nut_gap = 8.3 - 3.3 - 0.4
    motion.move(50, 15.4 - nut_gap, at(740), at(761))
    carry((49, 51), FOOT, -23, 803, 844)
    for j, start in [(49, 851), (43, 935), (40, 954), (46, 973)]:
        demo = j == 49
        if not demo:
            reveal((j, j + 2), start - 8)
        seated = start + (23 if demo else 13)
        tight = seated + (19 if demo else 6)
        lift = 23 * (1 - motion.ramp(at(start), at(seated)))
        motion.shift((j, j + 2), 3, -lift)
        # Carry the nut on the tip until it seats in the rail, then let
        # the foot close the remaining gap before the quarter turn.
        motion.shift(j + 1, 3, np.minimum(nut_gap, lift))
        motion.spin(j + 1, 3, at(seated), at(tight), -0.25)
        loose = 1.7 * (1 - motion.ramp(at(seated), at(tight)))
        motion.shift(j + 2, 3, -loose)
        # The static model trims the buried end to clear the cross screw.
        # Show the actual M5 x 16 length while it is out in the open.
        motion.state[:, j + 2, 0] = np.minimum(4, lift + loose)


def rear_idlers(motion: Motion) -> None:
    """04–05. Build both rear idlers and their side brackets."""

    def stack(ids: list[int], start: float, end: float) -> None:
        # Lead with the shim, then its wheel. The next item stays clear of
        # the shoulder until the previous one is almost seated.
        interval = (end - start) / (len(ids) + 0.25)
        for index, part in enumerate(ids):
            drop = start + index * interval
            height = 7 * (index + 1) + (13 if index == len(ids) - 1 else 0)
            seat = min(drop + 1.25 * interval, end)
            motion.add(part, drop - 0.07, height, drop, seat, fade=0.025)

    for side, mount, bracket, t in [(-1, 172, 185, 8.0), (1, 189, 203, 10.0)]:
        # The screw head needs the full width of the counterbore.
        # Drop the square nut into the adjacent pocket once it clears.
        if side < 0:
            motion.add(mount, 6.141, fade=0.027)
            motion.add(181, 6.233, 33, 6.27, 6.355, fade=0.018)
            motion.add(184, 6.371, 21, 6.435, 6.515)
            for n, (nut, dy) in enumerate([(183, -20), (182, 20)]):
                a = 6.65 + n * 0.145
                motion.add(nut, a - 0.06, (0, dy, 0), a, a + 0.133)
            # Finish the fade about half a second before each part descends.
            stack([173, 174, 175, 176, 179], 7.045, 7.528)
            stack([177, 178, 180], 7.533, 7.817)
        else:
            motion.add(mount, 9.096, fade=0.026)
            motion.place_idler(199, 33, 9.181)
            motion.place_idler(202, 21, 9.24)
            motion.place_idler(200, (0, -20, 0), 9.306)
            motion.place_idler(201, (0, 20, 0), 9.364)
            # Complete the rear pair, then start the front stack with
            # its 9 mm spacer. Both stacks use the long shoulder screw.
            rear = [(193, 7), (194, 14), (195, 21), (196, 28), (198, 48)]
            front = [(190, 7), (191, 14), (192, 21), (197, 41)]
            for n, (part, height) in enumerate(rear + front):
                motion.place_idler(part, height, 9.435 + n * 0.05)
        motion.travel(
            (mount, bracket - 1),
            (side * 190, 0, 119),
            (t + 0.125, t + 0.345, t + 0.468),
        )
        # Assemble the side plate off the rail. Both tips start 6 mm
        # outside the plate, with the longer screw in the upper hole.
        motion.add(bracket, t + 0.521, fade=0.024)
        motion.add(
            bracket + 3, t + 0.543, (side * 18, 0, 0), t + 0.585, t + 0.633, fade=0.014
        )
        motion.add(
            bracket + 2, t + 0.620, (side * 16, 0, 0), t + 0.662, t + 0.710, fade=0.014
        )
        motion.add(
            bracket + 1, t + 0.697, (-side * 12, 0, 0), t + 0.739, t + 0.782, fade=0.014
        )
        # The lower screw projects 6 mm through the plate. Leave
        # 0.4 mm showing past the 3.3 mm nut until it enters the slot.
        gap = 44 * (1 - motion.ramp(t + 0.796, t + 0.867))
        motion.shift((bracket, bracket + 3), 1, side * gap)
        motion.shift(bracket + 1, 1, -side * np.minimum(2.3, gap))
        motion.quarter_turn(bracket + 1, t + 0.877, t + 0.913)


def front_idlers(motion: Motion) -> None:
    """06. Seat the left idler before starting the right stack."""
    motion.add(207, 11.116, fade=0.021)
    motion.place_idler(211, 29, 11.172)
    motion.place_idler(212, (0, 21, 0), 11.224)
    motion.place_idler(208, 7, 11.282)
    motion.place_idler(209, 14, 11.332)
    motion.place_idler(210, 34, 11.382)
    motion.travel((207, 212), (49, -330, 30), (11.48, 11.55, 11.60))

    # The right wheel sits 9 mm higher on its spacer.
    motion.add(213, 11.665, fade=0.018)
    motion.place_idler(218, 29, 11.70)
    motion.place_idler(219, (0, 21, 0), 11.752)
    motion.place_idler(214, 7, 11.811)
    motion.place_idler(215, 14, 11.861)
    motion.place_idler(216, 21, 11.908)
    motion.place_idler(217, 41, 11.961)
    motion.travel((213, 219), (-49, -330, 30), (12.153, 12.285, 12.376))


def motors(motion: Motion) -> None:
    """07–09. Install both motors and their drive pulleys."""

    # Hold each motor part for half a second before inserting it.
    def insert(ids: Parts, offset: Delta, start: float, duration: float = 0.07) -> None:
        begin = start + 0.045
        motion.add(ids, start, offset, begin, begin + duration, fade=0.015)

    for t, motor, dx, corners, spacers, mounts in [
        (13, 220, -48, (222, 225, 223, 224), (229, 228), (227, 226)),
        (15, 230, 48, (233, 234, 232, 235), (238, 239), (236, 237)),
    ]:
        motion.add(motor, t + 0.132, fade=0.044)
        insert(motor + 1, 30, t + 0.215, 0.06)
        # Start all four screws, then seat opposite corners in sequence.
        for order, bolt in enumerate(corners):
            insert(bolt, 20, t + 0.38 + order * 0.1)
            tighten = t + 0.815 + order * 0.047
            motion.move(bolt, 2.1, tighten, tighten + 0.038)
            motion.spin(bolt, 3, tighten, tighten + 0.038, 0.5)
        insert(spacers[0], 26, t + 1.105)
        insert(spacers[1], 26, t + 1.205)
        motion.travel((motor, motor + 5), (dx, 164, 96), (t + 1.39, t + 1.51, t + 1.65))
        insert(mounts[0], 32, t + 1.656)
        insert(mounts[1], 32, t + 1.756)

    # Both set screws ride down in the hub with their sockets 1.5 mm proud.
    # The inward-facing shaft flat takes another 0.5 mm of travel.
    # Leave the hub still while the camera rounds it to the second socket.
    for pulley, direction, drop, flat_screw in [
        (240, 1, 17.18, 17.385),
        (243, -1, 17.82, 18.35),
    ]:
        insert((pulley, pulley + 2), 37, drop, 0.09)
        motion.move(pulley + 1, (3.5 * direction, 0, 0), flat_screw, flat_screw + 0.08)
        motion.spin(pulley + 1, 1, flat_screw, flat_screw + 0.08, 2 * direction)
        second = flat_screw + 0.19
        motion.move(pulley + 2, (0, -3 * direction, 0), second, second + 0.08)
        motion.spin(pulley + 2, 2, second, second + 0.08, -2 * direction)

    # Keep both motors loose until both ends of belt B are locked.
    motor_b = 4.5 * (1 - motion.ramp(34.235, 34.271))
    motor_a = -motor_b
    motion.shift(group(7, 8, (220, 229), (240, 242)), 1, motor_a)
    motion.shift(group(9, 10, (230, 239), (243, 245)), 1, motor_b)
    motion.state[:, 334, 10] = motor_a
    motion.state[:, 335, 10] = motor_b
