"""Assembly poses in Blender world coordinates, in mm.

IDs are indices into parts.NAMES.
Animation times are fractional pose numbers from the chapter keys.
"""

import math

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation import middle
from hardware.blender.animation.corners import FOOT, PLATE, at
from hardware.blender.animation.parts import NAMES

Parts = int | tuple[int, int] | list[int]
Vector = tuple[float, float, float]
Delta = float | Vector
Values = NDArray[np.float32]

PART_COUNT = len(NAMES)


def group(*ids: Parts) -> list[int]:
    """Expand inclusive part ID ranges and preserve first-seen order."""
    out: list[int] = []
    for i in ids:
        if isinstance(i, int):
            out.append(i)
        elif isinstance(i, tuple):
            out += range(i[0], i[1] + 1)
        else:
            out += list(i)
    return list(dict.fromkeys(out))


# Idler bearing details, end caps, decals and connectors follow their parents.
follow = {
    156: 448,
    160: 452,
    164: 456,
    169: 460,
    176: 464,
    178: 468,
    192: 472,
    196: 476,
    209: 480,
    216: 484,
}
extras = {i: group((j, j + 3)) for i, j in follow.items()}
extras.update(
    {
        220: [337, 338, 339, 340, 342],
        230: [341],
        253: [336],
        # Rotate the folded tripod base, lens and USB boot with the webcam.
        280: group(281, (349, 375)),
        277: group(278, 279, (345, 348)),
        287: group((288, 309), (383, 409), (412, 422)),
        324: group((325, 328)),
        329: group((330, 333)),
    }
)


def expand(ids: Parts) -> list[int]:
    return group(*[group(i, extras.get(i, [])) for i in group(ids)])


def xyz(d: Delta) -> Vector:
    return d if isinstance(d, tuple) else (0, 0, d)


def poses(time: NDArray[np.float64], bounds: NDArray[np.float64]) -> Values:
    """Return the tool stroke, XYZ offset, opacity, growth, rotation, axis and three travel values."""
    state = np.zeros((len(time), PART_COUNT, 11), np.float32)
    low, high = bounds[:, 0], bounds[:, 1]

    def ramp(a: float, b: float) -> Values:
        return middle.ease(time, a, b).astype("f")

    def shift(ids: Parts, axis: int, v: float | Values) -> None:
        for i in expand(ids):
            state[:, i, axis] += v

    def move(ids: Parts, d: Delta, a: float, b: float) -> None:
        for k, v in enumerate(xyz(d)):
            if v:
                shift(ids, k + 1, v * (1 - ramp(a, b)))

    def spin(ids: Parts, axis: int, a: float, b: float, rev: float = 1) -> None:
        for i in group(ids):
            state[:, i, 7] = axis
            state[:, i, 6] += rev * math.tau * (1 - ramp(a, b))

    def turn(ids: Parts, a: float, b: float) -> None:
        for i in group(ids):
            spin(i, 1 + int(np.argmin(high[i] - low[i])), a, b, 0.25)

    def add(
        ids: Parts,
        t: float,
        d: Delta = 0,
        a: float | None = None,
        b: float | None = None,
        rot: int = 0,
        *,
        fade: float = 0.06,
    ) -> None:
        for i in expand(ids):
            state[:, i, 4] = ramp(t, t + fade)
        if a is not None and b is not None:
            move(ids, d, a, b)
            if rot:
                spin(ids, rot, a + 0.03, b, 1.12)

    def screw(ids: Parts, d: Delta, a: float, b: float) -> None:
        add(ids, a - 0.055, d, a, b)

    def grow(ids: Parts, val: Values | NDArray[np.float64]) -> None:
        for i in group(ids):
            state[:, i, 5] = np.clip(val, 0, 1)
            state[:, i, 4] = val > 0

    def stack(ids: list[int], a: float, b: float, *, fade: float = 0.06) -> None:
        n = len(ids)
        for k, j in enumerate(ids):
            # Lead with the shim, then its wheel. The next item stays
            # clear of the shoulder until the previous one is almost seated.
            u = (b - a) / (n + 0.25)
            t = a + k * u
            d = 7 * (k + 1) + (13 if k == n - 1 else 0)
            add(j, t - 0.07, d, t, min(t + 1.25 * u, b), fade=fade)

    def timed(points: list[tuple[float, float]]) -> Values:
        v: float | Values = points[0][1]
        for (a, z), (b, y) in zip(points, points[1:], strict=False):
            if z != y:
                v = v + (y - z) * ramp(a, b)
        assert isinstance(v, np.ndarray)
        return v

    def travel(ids: Parts, d: Vector, when: Vector) -> None:
        a, b, c = when
        x, y, z = d
        move(ids, (x, y, 0), a, b)
        move(ids, z, b - 0.03, c)

    # Slide the first nut under both lips in one continuous motion.
    add([0, 3, 6, 11], 1)
    add(2, 2.085, (0, -48, 0), 2.22, 2.374)
    # Continue clockwise from bottom left. Allow more time for the longer
    # approach at bottom right before loading the top crossbeam.
    for nut, dy, start, end in [
        (1, 61, 2.58, 2.635),
        (5, 61, 2.645, 2.700),
        (4, -96, 2.713, 2.776),
    ]:
        add(nut, start - 0.065, (0, dy, 0), start, end)
    # Lay out both pairs at their actual 25 mm spacing. Feed the inner one
    # first at either end so no two nuts pass through each other.
    for nut, side, start, end in [
        (8, -1, 2.903, 2.969),
        (7, -1, 2.98, 3.034),
        (9, 1, 3.05, 3.101),
        (10, 1, 3.109, 3.16),
    ]:
        add(nut, 2.82, (side * 77, 0, 0), start, end)

    # Close both long sides with the preloaded nuts still captive.
    for rail, side in [(0, -1), (3, 1)]:
        move((rail, rail + 2), (side * 65, 0, 0), 3.332, 3.412)

    # Counterclockwise with the loaded crossbeam at the top. Show each pair
    # just before it slides in, keeping the sockets at a fixed orientation.
    for pair, side, start in [
        (12, -1, 3.458),
        (14, -1, 3.64),
        (16, 1, 3.665),
        (18, 1, 3.69),
    ]:
        reveal_at = 3.41 if pair == 12 else start - 0.016
        state[:, pair : pair + 2, 4] = ramp(
            reveal_at, reveal_at + (0.04 if pair == 12 else 0.014)
        )[:, None]
        # Lead with the upper screw in the demonstration. The slight delay
        # leaves the lower shaft visible as the first head enters its recess.
        for i in (pair, pair + 1):
            a = start + (0.02 if i == 12 else 0)
            duration = 0.058 if pair == 12 else 0.022
            move(i, (side * 44, 0, 0), a, a + duration)

    # Work beside the frame. Keep all the loose hardware attached during
    # the transfer, then approach each pair of slots along their normal.
    def reveal(ids: Parts, frame: int) -> None:
        for i in group(ids):
            state[:, i, 4] = ramp(at(frame), at(frame + 8))

    def carry(
        ids: tuple[int, int], stage: Vector, height: float, start: int, end: int
    ) -> None:
        origin = (low[ids[0]] + high[ids[0]]) * 0.5
        x, y, z = np.array(stage) - origin
        move(ids, (x, y, z - height), at(start), at(end))

    reveal(20, 9)
    for n in (0, 1):
        first = 62 + 25 * n
        reveal(23 + n, 40 + n * 10)
        move(23 + n, 17, at(first), at(first + 24))
        first = 140 + 23 * n
        reveal(21 + n, first - 12)
        move(21 + n, -13, at(first), at(first + 22))
        # Roll the two nuts into perpendicular alignment under the plate.
        spin(21 + n, 3, at(195 + n * 10), at(215 + n * 10), (2 * n - 1) / 8)
    carry((20, 24), PLATE, 25, 275, 322)
    for j, start in [(20, 333), (25, 449), (35, 470), (30, 491)]:
        demo = j == 20
        if not demo:
            reveal((j, j + 4), start - 8)
        seated = start + (31 if demo else 15)
        move((j, j + 4), 25, at(start), at(seated))
        for n in (0, 1):
            nut, bolt = j + 1 + n, j + 3 + n
            # Leave thread for the nut. Start the quarter turn only once
            # its narrow sides have entered the 6.2 mm slot mouth.
            move(nut, -1.4, at(start), at(seated))
            a = seated + (4 + n * 15 if demo else 0)
            b = a + (14 if demo else 6)
            spin(nut, 3, at(a), at(b), 0.25)
            move(bolt, 1.7, at(a), at(b))

    # Frame inverted. The long rails still run up the screen, so our first
    # foot is now at lower left and the other three follow counterclockwise.
    reveal(49, 586)
    reveal(51, 617)
    move(51, -37, at(642), at(694))
    reveal(50, 730)
    # Of the 8.3 mm of screw past the foot, leave 0.4 mm of tip visible
    # beyond the 3.3 mm nut so the loose fit reads in the close-up.
    nut_gap = 8.3 - 3.3 - 0.4
    move(50, 15.4 - nut_gap, at(740), at(761))
    carry((49, 51), FOOT, -23, 803, 844)
    for j, start in [(49, 851), (43, 935), (40, 954), (46, 973)]:
        demo = j == 49
        if not demo:
            reveal((j, j + 2), start - 8)
        seated = start + (23 if demo else 13)
        tight = seated + (19 if demo else 6)
        lift = 23 * (1 - ramp(at(start), at(seated)))
        shift((j, j + 2), 3, -lift)
        # Carry the nut on the tip until it seats in the rail, then let
        # the foot close the remaining gap before the quarter turn.
        shift(j + 1, 3, np.minimum(nut_gap, lift))
        spin(j + 1, 3, at(seated), at(tight), -0.25)
        loose = 1.7 * (1 - ramp(at(seated), at(tight)))
        shift(j + 2, 3, -loose)
        # The static model trims the buried end to clear the cross screw.
        # Show the actual M5 x 16 length while it is out in the open.
        state[:, j + 2, 0] = np.minimum(4, lift + loose)

    def place_idler(part: int, offset: Delta, start: float) -> None:
        # Hold each idler part at full opacity for about 12 frames.
        # Only the next fade overlaps the end of the previous insertion.
        add(part, start, offset, start + 0.022, start + 0.057, fade=0.007)

    # Rear idlers and their side brackets
    for o, j in [(-1, 172), (1, 189)]:
        left = o < 0
        # The screw head needs the full width of the counterbore.
        # Drop the square nut into the adjacent pocket once it clears.
        if left:
            add(j, 6.149)
            screw(181, 33, 6.24, 6.355)
            add(184, 6.371, 21, 6.435, 6.515)
            for n, (nut, dy) in enumerate([(183, -20), (182, 20)]):
                a = 6.65 + n * 0.145
                add(nut, a - 0.06, (0, dy, 0), a, a + 0.133)
            # Finish the fade about half a second before each part descends.
            stack([173, 174, 175, 176, 179], 7.045, 7.528, fade=0.025)
            stack([177, 178, 180], 7.533, 7.817, fade=0.025)
        else:
            add(j, 9.149, fade=0.028)
            place_idler(199, 33, 9.181)
            place_idler(202, 21, 9.24)
            place_idler(200, (0, -20, 0), 9.306)
            place_idler(201, (0, 20, 0), 9.364)
            # Complete the rear pair, then start the front stack with
            # its 9 mm spacer. Both stacks use the long shoulder screw.
            rear = [(193, 7), (194, 14), (195, 21), (196, 28), (198, 48)]
            front = [(190, 7), (191, 14), (192, 21), (197, 41)]
            for n, (part, height) in enumerate(rear + front):
                place_idler(part, height, 9.435 + n * 0.05)
        t: float = 8 if left else 10
        h = 185 if left else 203
        travel((j, h - 1), (o * 190, 0, 119), (t + 0.125, t + 0.345, t + 0.468))
        # Assemble the side plate off the rail. Both tips start 6 mm
        # outside the plate, with the longer screw in the upper hole.
        if left:
            add(185, 8.521)
            screw(188, (-18, 0, 0), 8.594, 8.64)
            screw(187, (-16, 0, 0), 8.613, 8.659)
            add(186, 8.662, (12, 0, 0), 8.722, 8.766)
        else:
            add(203, 10.521, fade=0.024)
            add(206, 10.543, (18, 0, 0), 10.585, 10.633, fade=0.014)
            add(205, 10.620, (16, 0, 0), 10.662, 10.710, fade=0.014)
            add(204, 10.697, (-12, 0, 0), 10.739, 10.782, fade=0.014)
        # The lower screw projects 6 mm through the plate. Leave
        # 0.4 mm showing past the 3.3 mm nut until it enters the slot.
        gap = 44 * (1 - ramp(t + (0.782 if left else 0.796), t + 0.867))
        shift((h, h + 3), 1, o * gap)
        shift(h + 1, 1, -o * np.minimum(2.3, gap))
        turn(h + 1, t + 0.877, t + 0.913)
    # Build and seat each front idler before moving on to the other side.
    add(207, 11.116, fade=0.026)
    place_idler(211, 29, 11.172)
    place_idler(212, (0, 21, 0), 11.224)
    place_idler(208, 7, 11.282)
    place_idler(209, 14, 11.332)
    place_idler(210, 34, 11.382)
    travel((207, 212), (49, -330, 30), (11.48, 11.55, 11.60))

    # The right wheel sits 9 mm higher on its spacer.
    add(213, 11.654, fade=0.018)
    place_idler(218, 29, 11.70)
    place_idler(219, (0, 21, 0), 11.752)
    place_idler(214, 7, 11.811)
    place_idler(215, 14, 11.861)
    place_idler(216, 21, 11.908)
    place_idler(217, 41, 11.961)
    travel((213, 219), (-49, -330, 30), (12.153, 12.285, 12.376))

    # Hold each motor part for half a second before inserting it.
    def insert(ids: Parts, offset: Delta, start: float, duration: float = 0.07) -> None:
        begin = start + 0.045
        add(ids, start, offset, begin, begin + duration, fade=0.015)

    for t, motor, dx, corners, spacers, mounts in [
        (13, 220, -48, (222, 225, 223, 224), (229, 228), (227, 226)),
        (15, 230, 48, (233, 234, 232, 235), (238, 239), (236, 237)),
    ]:
        add(motor, t + 0.132, fade=0.044)
        insert(motor + 1, 30, t + 0.24)
        # Start all four screws, then seat opposite corners in sequence.
        for order, bolt in enumerate(corners):
            insert(bolt, 20, t + 0.38 + order * 0.1)
            tighten = t + 0.815 + order * 0.047
            move(bolt, 2.1, tighten, tighten + 0.038)
            spin(bolt, 3, tighten, tighten + 0.038, 0.5)
        insert(spacers[0], 26, t + 1.105)
        insert(spacers[1], 26, t + 1.205)
        travel((motor, motor + 5), (dx, 164, 96), (t + 1.39, t + 1.51, t + 1.65))
        insert(mounts[0], 32, t + 1.656)
        insert(mounts[1], 32, t + 1.756)

    # Both set screws ride down in the hub with their sockets 1.5 mm proud.
    # The inward-facing shaft flat takes another 0.5 mm of travel.
    for pulley, direction, drop, flat_screw in [
        (240, 1, 17.18, 17.385),
        (243, -1, 17.82, 18.35),
    ]:
        insert((pulley, pulley + 2), 37, drop, 0.09)
        move(pulley + 1, (3.5 * direction, 0, 0), flat_screw, flat_screw + 0.12)
        spin(pulley + 1, 1, flat_screw, flat_screw + 0.12, 2 * direction)
        second = flat_screw + 0.155
        move(pulley + 2, (0, -3 * direction, 0), second, second + 0.12)
        spin(pulley + 2, 2, second, second + 0.12, -2 * direction)

    # Keep both motors loose until both ends of belt B are locked.
    bm = 4.5 * (1 - ramp(34.235, 34.271))
    am = -bm
    shift(group(7, 8, (220, 229), (240, 242)), 1, am)
    shift(group(9, 10, (230, 239), (243, 245)), 1, bm)

    # Drop the M3 × 8 screw onto the floor of the counterbore. Two turns
    # then draw the T-nut up 1 mm while the screw head stays seated.
    add(73, 19.33, 16, 19.405, 19.54, fade=0.025)
    add(74, 19.62, -4.5, 19.695, 19.785, fade=0.025)
    spin(73, 3, 19.79, 19.91, 2)
    move(74, -1, 19.79, 19.91)

    # Reveal all other pairs together, then carry the loaded rails over
    # their slots before lowering them one at a time.
    add(group((75, 96), (99, 122)), 20.30, fade=0.14)
    for rail, side, mount in ((71, -1, 21.075), (97, 1, 21.41)):
        add([rail, rail + 1], 18.97, fade=0.002)
        parts = (rail, rail + 25)
        move(parts, (side * (middle.RAIL_X - 105), -438, 0), *middle.RAIL_TRANSFER)
        move(parts, 70, mount, mount + 0.16)
        for index in range(12):
            bolt = rail + 2 + 2 * index
            nut = bolt + 1
            # Leave 1 mm of thread in each hanging nut. After the nuts
            # lock, the rail settles the last millimetre under the heads.
            lock = mount + 0.163 + index * 0.009
            move(nut, -3, lock, lock + 0.003)
            spin(nut, 3, lock, lock + 0.003, 0.25)
            # Tighten the middle pairs while the carriage is at the rear,
            # then work outward once its return clears the remaining screws.
            pair = max(5 - index, index - 6)
            tighten = (25.53, 25.57, 25.74, 25.78, 25.82, 25.86)[pair]
            move(bolt, 1, tighten, tighten + 0.073)
        move([rail, rail + 1], 1, mount + 0.27, mount + 0.29)

    # Finish the left joint before revealing the right one. On each
    # carriage seat the plate, then fit the screws in diagonal pairs.
    add(123, 22.215, 29, 22.27, 22.345, fade=0.02)
    add(128, 22.76, 29, 22.81, 22.86, fade=0.02)
    for joint, show, diagonal, opposite, duration in (
        (123, 22.355, 22.405, 22.47, 0.055),
        (128, 22.87, 22.92, 22.97, 0.045),
    ):
        add((joint + 1, joint + 4), show, fade=0.02)
        move([joint + 1, joint + 4], 39, diagonal, diagonal + duration)
        move([joint + 2, joint + 3], 39, opposite, opposite + duration)

    # Load one nut from each end. Slide the beam under the front frame,
    # pause beneath the joints for the change of view, then lift it.
    add(133, 23.29, fade=0.045)
    add(134, 23.365, (-32, 0, 0), 23.45, 23.57, fade=0.035)
    add(135, 23.58, (32, 0, 0), 23.665, 23.778, fade=0.035)
    _, dy, dz = middle.BEAM_STAGE - bounds[133].mean(axis=0)
    move((133, 135), (0, dy, 0), 23.98, 24.11)
    move((133, 135), dz, 24.29, 24.392)
    add(136, 24.443, 34, 24.526, 24.65, fade=0.031)
    add(137, 24.68, 34, 24.758, 24.855, fade=0.031)

    # Keep the carriage centered until the travel check. Seat the first
    # screw, catch the nut on its tip, then show the other pairs.
    add([138, 139], 26.099, fade=0.014)
    add(140, 26.137, 21, 26.178, 26.25, fade=0.014)
    add(141, 26.258, -12, 26.299, 26.36, fade=0.014)
    spin(140, 3, 26.36, 26.414, 2)
    move(141, -1, 26.36, 26.414)
    add((142, 153), 26.424, fade=0.021)

    # Keep the nut bosses 2 mm below the rail so they can turn inside the
    # channel. Draw them against the slot lips after the quarter turn.
    lift = middle.X_RAIL_LIFT * (1 - ramp(26.7, 26.845))
    shift((138, 153), 3, lift)
    nuts = list(range(141, 154, 2))
    slack = 2 * (1 - ramp(26.91, 26.98))
    shift(nuts, 3, -np.minimum(4, lift + slack))
    spin(nuts, 3, 26.85, 26.908, 0.25)

    # Finish each idler before showing the next nut. The front pockets
    # open diagonally toward the rail, the rear pockets straight back.
    for t, nut, first_ring, entry in middle.GANTRY_IDLERS:
        place_idler(nut, entry, t)
        start = t + middle.IDLER_DROP
        wheel, bolt = nut - 2, nut - 1
        for part in range(first_ring, bolt):
            place_idler(part, 12, start)
            start += 0.05
        place_idler(bolt, high[wheel, 2] - low[bolt, 2] + 7, start)

    # Belt paths and clamp
    grow(334, middle.belt_progress(time))
    grow(335, middle.belt_progress(time, upper=True))
    # Turn the loose clamp over about the line through both slot mouths.
    # This pivot sits 0.255 mm forward and 4.9 mm below the clamp centre.
    add(246, 31.13, fade=0.02)
    upright = ramp(31.933, 32.022)
    roll = -math.pi * (ramp(31.185, 31.31) - upright)
    state[:, 246, 0] = roll
    shift(246, 2, -0.255 * (1 - np.cos(roll)) - 4.9 * np.sin(roll))
    shift(246, 3, -4.9 * (1 - np.cos(roll)) + 0.255 * np.sin(roll))
    move(246, 27, 32.085, 32.248)
    # Bring the tips up to the open slots, thread left then right, and
    # unwind both tips together with the clamp before seating it.
    raised = ramp(31.345, 31.447)
    state[:, 334, 7] = -math.pi * (raised - upright)
    state[:, 334, 0] = 27 * (raised - ramp(32.085, 32.248))
    state[:, 334, 6] = 0.5 * (ramp(31.58, 31.725) + ramp(31.749, 31.834))
    # Fit opposite corners in turn. Start the front screws higher so
    # their tips clear the rear holes in the angled view.
    for n, (bolt, drop) in enumerate(((247, 44), (250, 33), (248, 33), (249, 44))):
        t = 32.32 + n * 0.035
        add(bolt, t, drop, t + 0.014, t + 0.034, fade=0.005)
    # Seat the returning left end first, then the starting end on the right.
    state[:, 335, 6] = 0.5 * (ramp(34.094, 34.134) + ramp(34.142, 34.179))
    # Stylus
    add([253, 254, 255], 35.96)
    # The tip first meets the stud 4 mm below its seated position.
    add(256, 36.341, -8, 36.438, 36.505, fade=0.031)
    move(256, -4, 36.505, 36.639)
    spin(256, 3, 36.505, 36.639, -8)
    # Stage the solenoid in front of the holder during the straight-on
    # view, then bring the entire solenoid up to the stationary plate.
    add(257, 38.055, fade=0.025)
    gap = 24 * (ramp(38.017, 38.049) - ramp(38.155, 38.211))
    shift(group((253, 256), (426, 429)), 2, -gap)
    # End the copper just under the insulation at the housing seam.
    grow(429, 0.36 * ramp(38.815, 38.833))
    for i, show, start, contact, finish in [
        (258, 39.578, 39.72, 39.77, 39.815),
        (259, 39.828, 39.861, 39.89, 39.918),
    ]:
        add(i, show, (0, 30, 0), start, contact, fade=0.022)
        move(i, (0, 4, 0), contact, finish)
        spin(i, 2, contact, finish, 2)
    # Two flat square nuts followed by the upright nut on each side.
    for ids, dx, reveal_at in [
        ((267, 266, 271), 20, 40.182),
        ((265, 264, 270), -20, 40.525),
    ]:
        for n, nut in enumerate(ids):
            show = reveal_at + n * 0.072
            add(nut, show, (dx, 0, 0), show + 0.021, show + 0.062, fade=0.01)
    # Bring the tip clear of the clamp, align the plate, then lower it.
    stylus = group((253, 259), (426, 429))
    move(stylus, (0, -351, 0), 40.752, 40.908)
    move(stylus, 47, 40.752, 40.806)
    move(stylus, 68, 40.926, 41.007)
    # Work across the diagonal on top. Turn the screws as they seat.
    for n, bolt in enumerate([260, 263, 261, 262]):
        show = 41.101 + n * 0.085
        add(bolt, show, 18, show + 0.025, show + 0.054, fade=0.012)
        move(bolt, 4, show + 0.054, show + 0.076)
        spin(bolt, 3, show + 0.054, show + 0.076, 2)
    for bolt, show in [(268, 41.546), (269, 41.64)]:
        add(bolt, show, (0, -23, 0), show + 0.026, show + 0.06, fade=0.012)
        move(bolt, (0, -4, 0), show + 0.06, show + 0.086)
        spin(bolt, 2, show + 0.06, show + 0.086, -2)
    # Preload the two beams from below, then the four bed ears from above.
    # Demonstrate one pair, then reveal the three matching pairs together.
    add([52, 57], 42.038, fade=0.034)
    add(53, 42.255, -26.5, 42.294, 42.367, fade=0.02)
    add(55, 42.384, 14.5, 42.425, 42.496, fade=0.02)
    add([54, 56, 58, 59, 60, 61], 42.655, fade=0.075)
    add(62, 42.982, fade=0.038)
    add(63, 43.211, 19, 43.265, 43.354, fade=0.024)
    add(67, 43.372, -13, 43.418, 43.504, fade=0.024)
    add([64, 65, 66, 68, 69, 70], 43.7, fade=0.106)

    # Keep the countersunk heads flush. Start the nuts on the last 1.65 mm
    # of thread, then take up the extra clearance as they enter the slots.
    move((62, 70), 69, 44.132, 44.421)
    move((67, 70), -1.8, 44.37, 44.421)
    for bolt, start in [(63, 44.438), (64, 44.64), (66, 44.696), (65, 44.752)]:
        move(bolt + 4, -1.55, start, start + 0.051)
        spin(bolt, 3, start, start + 0.051, 2)
        spin(bolt + 4, 3, start, start + 0.025, 0.25)
    travel((52, 70), (0, -393, -71), (45.181, 45.33, 45.563))
    # Keep the button heads against the beams while the loose nuts enter the frame.
    move([55, 56, 60, 61], 2.5, 45.506, 45.563)
    for bolt, start in [(54, 45.578), (59, 45.724), (58, 45.761), (53, 45.798)]:
        move(bolt + 2, 1.95, start, start + 0.035)
        spin(bolt, 3, start, start + 0.035, -2)
        spin(bolt + 2, 3, start, start + 0.018, -0.25)

    # Controller bracket. Seat both flat heads on the standoff side,
    # then start a drop-in nut on each protruding tip behind the rib.
    add(282, 47.075, fade=0.025)
    for bolt, show in [(283, 47.206), (284, 47.295)]:
        add(bolt, show, (0, 30, 0), show + 0.026, show + 0.071, fade=0.013)
    for nut, show in [(285, 47.451), (286, 47.519)]:
        add(nut, show, (0, -17, 0), show + 0.021, show + 0.061, fade=0.012)
    move((282, 286), (0, 114, 0), 47.671, 47.799)
    move([285, 286], (0, -2.4, 0), 47.779, 47.799)
    for bolt, start in [(283, 47.81), (284, 47.846)]:
        move(bolt + 2, (0, -1.95, 0), start, start + 0.031)
        spin(bolt, 2, start, start + 0.031, 2)
        spin(bolt + 2, 2, start, start + 0.016, 0.25)

    # The square recesses face the frame. Below the beam, slide the
    # nuts up the gap behind the plate before pressing them into place.
    for nut, show in [(314, 47.995), (315, 48.056)]:
        add(nut, show, (0, -15, 0), show + 0.021, show + 0.055, fade=0.012)
    for nut, show in [(316, 48.205), (317, 48.268)]:
        add(nut, show, -13, show + 0.019, show + 0.049, fade=0.012)
        move(nut, (0, -1.3, 0), show + 0.049, show + 0.06)

    # Populate the loose PCB first. The top two sockets are X and Y.
    add(287, 48.499, fade=0.006)
    add(324, 48.548, (0, 28, 0), 48.592, 48.614, fade=0.004)
    add(329, 48.618, (0, 28, 0), 48.627, 48.645, fade=0.004)
    for sink, show in [(410, 48.67), (411, 48.698)]:
        add(sink, show, (0, 20, 0), show + 0.008, show + 0.024, fade=0.004)

    # Move the populated board as a unit and fasten opposite corners.
    move([287, 324, 329, 410, 411], (0, 94, 0), 48.761, 48.791)
    for n, bolt in enumerate((310, 313, 311, 312)):
        show = 48.802 + n * 0.03
        add(bolt, show, (0, 20, 0), show + 0.008, show + 0.02, fade=0.005)
        move(bolt, (0, 2.4, 0), show + 0.02, show + 0.029)
        spin(bolt, 2, show + 0.02, show + 0.029, 2)

    # Keep the socket upright and the two nuts loose until both enter the beam.
    add(318, 49.092, fade=0.024)
    for bolt, show in [(320, 49.177), (319, 49.287)]:
        add(bolt, show, (0, 26, 0), show + 0.032, show + 0.093, fade=0.015)
    for nut, show in [(322, 49.409), (321, 49.494)]:
        add(nut, show, (0, -17, 0), show + 0.024, show + 0.068, fade=0.012)
    move((318, 322), (0, 76, 0), 49.645, 49.81)
    move([321, 322], (0, -2.4, 0), 49.788, 49.81)
    for bolt, start in [(320, 49.828), (319, 49.893)]:
        move(bolt + 2, (0, -1.95, 0), start, start + 0.053)
        spin(bolt, 2, start, start + 0.053, 2)
        spin(bolt + 2, 2, start, start + 0.027, 0.25)

    # Seat the fixed end first. Keep the free end above the carriage
    # until both sockets are in view. Wrap only after laying all three leads.
    add(323, 50.084, 48, 50.093, 50.166)
    state[:, 323, 10] = 1 - ramp(50.235, 50.288)
    grow(425, ramp(50.653, 50.773))
    # Fade the prepared leads before tracing their installed paths. Each
    # wire stops just beyond its inlet until the rear view is steady.
    fade = ramp(38.22, 38.243)
    stock = ramp(36.015, 36.06) - fade
    ground = timed(
        [
            (38.829, 0),
            (38.87, 0.067),
            (38.94, 0.067),
            (39.057, 0.324),
            (39.204, 0.324),
            (39.321, 1),
        ]
    )
    # Reveal the insulated tail and its stripped tip in one continuous pull.
    ground_tail = ramp(53.605, 53.79)
    grow(430, (ground_tail - 0.92) / 0.08)
    # Stop at knot 106, about 15 mm past the tie, until the wiring step.
    for i, p, q in [
        (426, 0.196, 0.7683133),
        (427, 0.211, 0.7802666),
        (428, 0.229, 0.8535813),
    ]:
        if i == 428:
            g = p * ground
        else:
            inlet, delay = (0.263, 0.0) if i == 426 else (0.298, 0.007)
            enter = ramp(38.277 + delay, 38.35 + delay)
            lift = ramp(38.518 + delay, 38.632 + delay)
            g = p * (stock + inlet * enter + (1 - inlet) * lift)
        g += (q - p) * ramp(50.501, 50.637)
        if i == 428:
            g += (1 - q) * np.minimum(ground_tail / 0.92, 1)
        else:
            g += (1 - q) * ramp(52.82, 53.055)
        grow(i, g)
        if i != 428:
            state[time < 38.25, i, 4] *= 1 - fade[time < 38.25]

    # Finish the complete B-to-X run before introducing the A-to-Y1 lead.
    for j, side, length, show, start, end, route, arrive, plug in (
        (440, 1, 300, 51.155, 51.288, 51.369, 51.504, 51.716, 51.80),
        (432, -1, 207, 52.074, 52.142, 52.203, 52.287, 52.446, 52.533),
    ):
        add([j, j + 1], show, (side * 8, 0, 0), start, end, fade=0.034)
        add([j + 2, j + 3], arrive - 0.016, (0, 20, 0), plug, plug + 0.067, fade=0.016)
        tail = 9 / length
        for i in range(j + 4, j + 8):
            state[:, i, 1] = state[:, j, 1]
            state[:, i, 4] = state[:, j, 4]
            state[:, i, 5] = tail * ramp(show, show + 0.034) + (1 - tail) * ramp(
                route, arrive
            )
            state[:, i, 9] = state[:, j + 2, 2]

    # Lower both stripped ends into the spindle block together.
    state[:, 426:428, 10] = 7 * (1 - ramp(53.285, 53.39))[:, None]

    # Build the camera bracket one fastener at a time. Leave the drop-in
    # nut engaged by 3 mm until it turns inside the slot in the next shot.
    add(272, 54.069, fade=0.01)
    add(275, 54.12465, -26, 54.1425, 54.1663, fade=0.008)
    add(276, 54.19535, 20, 54.20935, 54.2335, fade=0.007)
    spin(276, 3, 54.217, 54.2335, 1.12)
    add(273, 54.24295, (22, 0, 0), 54.2566, 54.2811, fade=0.007)
    add(274, 54.3084, (-13, 0, 0), 54.32275, 54.34445, fade=0.007)
    add(277, 54.4225, 32, 54.5415, 54.6045, fade=0.021)

    # Bring the socket up to the stud, then turn the whole camera about
    # the bore as it seats. Its lens finishes facing the phone bed.
    add(280, 54.79, (-32, 0, 0), 54.82255, 54.8845, fade=0.018)
    move(280, (-10, 0, 0), 54.8845, 54.9496)
    angle = -math.radians(70) * (1 - ramp(54.8845, 54.9496))
    c, s = np.cos(angle), np.sin(angle)
    pivot = bounds[278].mean(axis=0)
    for i in expand(280):
        _, dy, dz = bounds[i].mean(axis=0) - pivot
        state[:, i, 2] += (c - 1) * dy - s * dz
        state[:, i, 3] += s * dy + (c - 1) * dz
        state[:, i, 6] = angle
        state[:, i, 7] = 1
    # Approach the lower slot from outside. Pause before the last
    # 32 mm of travel so both grooves and the hanging nut are visible.
    assembly = group((272, 277), 280)
    move(assembly, (258, 0, 0), 55.102, 55.233)
    move(assembly, (32, 0, 0), 55.321, 55.392)
    turn(274, 55.415, 55.446)
    move(274, (-3, 0, 0), 55.446, 55.478)
    spin(273, 1, 55.415, 55.478, 1.5)

    # Secure the USB lead after it has passed both tie positions.
    grow(376, 0.56 * ramp(55.635, 55.729) + 0.44 * ramp(55.805, 55.902))
    add(377, 55.732, fade=0.022)
    add(378, 55.769, fade=0.022)
    add((379, 382), 55.893, fade=0.019)
    # The gantry stays centered after the belt checks.
    x = timed(
        [
            (27, 0),
            (26.99, 0),
            (27.115, -50),
            (27.29, 50),
            (27.415, 0),
            (35.277, 0),
            (35.431, -50),
            (35.695, 50),
            (35.901, 0),
        ]
    )
    y = timed(
        [
            (25, 0),
            (25.035, 0),
            (25.19, -77),
            (25.55, 68),
            (25.745, 0),
            (27.61, 0),
            (27.69, 70),
            (27.814, -74),
            (27.905, 0),
            (35.274, 0),
            (35.436, 68),
            (35.69, -78),
            (35.904, 0),
        ]
    )
    # Show the support flex once before binding the leads.
    check = ramp(50.308, 50.362) - ramp(50.38, 50.435)
    state[:, 323, 8] = 19 * check
    state[:, 323, 9] = -25 * check
    x += state[:, 323, 8]
    y += state[:, 323, 9]
    # Before wrapping, the loose leads travel with the assembly.
    shift((426, 428), 1, x)
    shift((426, 428), 2, y)
    state[:, 334, 10] = am
    state[:, 335, 10] = bm
    # Rotate smooth wheels during the free-spin check. Then couple wheel motion to gantry travel.
    for wheel in (174, 176, 178, 192, 194, 196, 209, 216):
        for i in expand(wheel):
            state[:, i, 6] = np.pi * 4 * (1 - ramp(12.63, 12.945))
            state[:, i, 7] = 3
    gantry(state, x, y, time >= 34)
    if np.any(time >= 18.97):
        middle.adjust(time, state)
    return state


def gantry(
    state: Values, x: Values, y: Values, coupled: NDArray[np.bool_] | bool = True
) -> None:
    """Translate the CoreXY stages and couple the pulleys to belt travel."""
    head = group((246, 250), (253, 271), 429)
    state[:, expand(group(139, head)), 1] += x[:, None]
    state[:, expand(group(72, 98, (123, 171), head)), 2] += y[:, None]
    state[:, 334:336, 8] = x[:, None]
    state[:, 334:336, 9] = y[:, None]
    for wheel, phase in [
        (160, x),
        (164, -x),
        (156, x),
        (169, -x),
        (209, x + y),
        (178, x + y),
        (174, x + y),
        (194, x + y),
        (216, y - x),
        (192, y - x),
        (196, y - x),
        (176, y - x),
        (240, -x - y),
        (243, x - y),
    ]:
        for i in expand(wheel):
            state[:, i, 6] += np.where(
                coupled, phase / (6.37 if wheel in (240, 243, 160, 169) else 7.05), 0
            )
            state[:, i, 7] = 3
