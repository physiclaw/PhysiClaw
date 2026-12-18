"""Chapters 10–18. Build the gantry and attach the stylus."""

import math

import numpy as np

from hardware.blender.animation import timing
from hardware.blender.animation.motion.tracks import Motion, group


def y_rails(motion: Motion) -> None:
    """10. Load the two rails, carry them to the frame and seat each pair."""
    # Drop the M3 × 8 screw onto the floor of the counterbore. Two turns
    # then draw the T-nut up 1 mm while the screw head stays seated.
    motion.add(73, 19.33, 16, 19.405, 19.54, fade=0.025)
    motion.add(74, 19.62, -4.5, 19.695, 19.785, fade=0.025)
    motion.spin(73, 3, 19.79, 19.91, 2)
    motion.move(74, -1, 19.79, 19.91)

    # Reveal all other pairs together, then carry the loaded rails over
    # their slots before lowering them one at a time.
    motion.add(group((75, 96), (99, 122)), 20.30, fade=0.14)
    for rail, side, mount in ((71, -1, 21.075), (97, 1, 21.41)):
        # Reveal both rails during the opening hold, before the camera moves in.
        motion.add([rail, rail + 1], 19.0)
        parts = (rail, rail + 25)
        motion.move(
            parts, (side * (timing.RAIL_X - 105), -438, 0), *timing.RAIL_TRANSFER
        )
        motion.move(parts, 70, mount, mount + 0.16)
        for index in range(12):
            bolt = rail + 2 + 2 * index
            nut = bolt + 1
            # Leave 1 mm of thread in each hanging nut. After the nuts
            # lock, the rail settles the last millimetre under the heads.
            lock = mount + 0.163 + index * 0.009
            motion.move(nut, -3, lock, lock + 0.003)
            motion.spin(nut, 3, lock, lock + 0.003, 0.25)
            # Tighten the middle pairs while the carriage is at the rear,
            # then work outward once its return clears the remaining screws.
            pair = max(5 - index, index - 6)
            tighten = (25.53, 25.57, 25.74, 25.78, 25.82, 25.86)[pair]
            motion.move(bolt, 1, tighten, tighten + 0.073)
        motion.move([rail, rail + 1], 1, mount + 0.27, mount + 0.29)


def crossbeam(motion: Motion) -> None:
    """11. Attach the joints and raise the beam into position."""
    # Finish the left joint before revealing the right one. On each
    # carriage seat the plate, then fit the screws in diagonal pairs.
    motion.add(123, 22.215, 29, 22.27, 22.345, fade=0.02)
    motion.add(128, 22.76, 29, 22.81, 22.86, fade=0.02)
    for joint, show, diagonal, opposite, duration in (
        (123, 22.355, 22.405, 22.47, 0.055),
        (128, 22.87, 22.92, 22.97, 0.045),
    ):
        motion.add((joint + 1, joint + 4), show, fade=0.02)
        motion.move([joint + 1, joint + 4], 39, diagonal, diagonal + duration)
        motion.move([joint + 2, joint + 3], 39, opposite, opposite + duration)

    # Load one nut from each end. Slide the beam under the front frame,
    # pause beneath the joints for the change of view, then lift it.
    motion.add(133, 23.29, fade=0.045)
    motion.add(134, 23.365, (-32, 0, 0), 23.45, 23.57, fade=0.035)
    motion.add(135, 23.58, (32, 0, 0), 23.665, 23.778, fade=0.035)
    _, dy, dz = timing.BEAM_STAGE - motion.bounds[133].mean(axis=0)
    motion.move((133, 135), (0, dy, 0), 23.98, 24.11)
    motion.move((133, 135), dz, 24.29, 24.392)
    motion.add(136, 24.443, 34, 24.526, 24.65, fade=0.031)
    motion.add(137, 24.68, 34, 24.758, 24.855, fade=0.031)


def x_rail(motion: Motion) -> None:
    """12. Install the X rail with its carriage centred."""
    # Keep the carriage centered until the travel check. Seat the first
    # screw, catch the nut on its tip, then show the other pairs.
    motion.add([138, 139], 26.025, fade=0.042)
    motion.add(140, 26.137, 21, 26.178, 26.25, fade=0.014)
    motion.add(141, 26.258, -12, 26.299, 26.36, fade=0.014)
    motion.spin(140, 3, 26.36, 26.414, 2)
    motion.move(141, -1, 26.36, 26.414)
    motion.add((142, 153), 26.424, fade=0.021)

    # Keep the nut bosses 2 mm below the rail so they can turn inside the
    # channel. Draw them against the slot lips after the quarter turn.
    lift = timing.X_RAIL_LIFT * (1 - motion.ramp(26.7, 26.845))
    motion.shift((138, 153), 3, lift)
    nuts = list(range(141, 154, 2))
    slack = 2 * (1 - motion.ramp(26.91, 26.98))
    motion.shift(nuts, 3, -np.minimum(4, lift + slack))
    motion.spin(nuts, 3, 26.85, 26.908, 0.25)


def idlers(motion: Motion) -> None:
    """13. Fit the wheels at the four gantry pockets."""
    # Finish each idler before showing the next nut. The front pockets
    # open diagonally toward the rail, the rear pockets straight back.
    for t, nut, first_ring, entry in timing.GANTRY_IDLERS:
        motion.place_idler(nut, entry, t)
        start = t + timing.IDLER_DROP
        wheel, bolt = nut - 2, nut - 1
        for part in range(first_ring, bolt):
            motion.place_idler(part, 12, start)
            start += 0.05
        motion.place_idler(
            bolt, motion.bounds[wheel, 1, 2] - motion.bounds[bolt, 0, 2] + 7, start
        )


def belts(motion: Motion) -> None:
    """14–15. Feed the belts and seat their ends in the clamp."""
    motion.grow(334, timing.belt_progress(motion.time))
    motion.grow(335, timing.belt_progress(motion.time, upper=True))
    # Turn the loose clamp over about the line through both slot mouths.
    # This pivot sits 0.255 mm forward and 4.9 mm below the clamp centre.
    motion.add(246, 31.13, fade=0.02)
    upright = motion.ramp(31.933, 32.022)
    roll = -math.pi * (motion.ramp(31.185, 31.31) - upright)
    motion.state[:, 246, 0] = roll
    motion.shift(246, 2, -0.255 * (1 - np.cos(roll)) - 4.9 * np.sin(roll))
    motion.shift(246, 3, -4.9 * (1 - np.cos(roll)) + 0.255 * np.sin(roll))
    motion.move(246, 27, 32.085, 32.248)
    # Bring the tips up to the open slots, thread left then right, and
    # unwind both tips together with the clamp before seating it.
    raised = motion.ramp(31.345, 31.447)
    motion.state[:, 334, 7] = -math.pi * (raised - upright)
    motion.state[:, 334, 0] = 27 * (raised - motion.ramp(32.085, 32.248))
    motion.state[:, 334, 6] = 0.5 * (
        motion.ramp(31.58, 31.725) + motion.ramp(31.749, 31.834)
    )
    # Fit opposite corners in turn. Start the front screws higher so
    # their tips clear the rear holes in the angled view.
    for n, (bolt, drop) in enumerate(((247, 44), (250, 33), (248, 33), (249, 44))):
        t = 32.32 + n * 0.035
        motion.add(bolt, t, drop, t + 0.014, t + 0.034, fade=0.005)
    # Seat the returning left end first, then the starting end on the right.
    motion.state[:, 335, 6] = 0.5 * (
        motion.ramp(34.094, 34.134) + motion.ramp(34.142, 34.179)
    )


def stylus(motion: Motion) -> None:
    """16–18. Prepare the solenoid and attach it to the clamp."""
    motion.add([253, 254, 255], 36.04, fade=0.035)
    # The tip first meets the stud 4 mm below its seated position.
    motion.add(256, 36.341, -8, 36.438, 36.505, fade=0.031)
    motion.move(256, -4, 36.505, 36.639)
    motion.spin(256, 3, 36.505, 36.639, -8)
    # Stage the solenoid in front of the holder during the straight-on
    # view, then bring the entire solenoid up to the stationary plate.
    motion.add(257, 38.055, fade=0.025)
    gap = 24 * (motion.ramp(38.017, 38.049) - motion.ramp(38.155, 38.211))
    motion.shift(group((253, 256), (426, 429)), 2, -gap)
    # End the copper just under the insulation at the housing seam.
    motion.grow(429, 0.36 * motion.ramp(38.815, 38.833))
    for i, show, start, contact, finish in [
        (258, 39.578, 39.72, 39.77, 39.815),
        (259, 39.828, 39.861, 39.89, 39.918),
    ]:
        motion.add(i, show, (0, 30, 0), start, contact, fade=0.022)
        motion.move(i, (0, 4, 0), contact, finish)
        motion.spin(i, 2, contact, finish, 2)
    # Two flat square nuts followed by the upright nut on each side.
    for ids, dx, reveal_at in [
        ((267, 266, 271), 20, 40.182),
        ((265, 264, 270), -20, 40.525),
    ]:
        for n, nut in enumerate(ids):
            show = reveal_at + n * 0.072
            motion.add(nut, show, (dx, 0, 0), show + 0.021, show + 0.062, fade=0.01)
    # Bring the tip clear of the clamp, align the plate, then lower it.
    stylus = group((253, 259), (426, 429))
    motion.move(stylus, (0, -351, 0), 40.752, 40.908)
    motion.move(stylus, 47, 40.752, 40.806)
    motion.move(stylus, 68, 40.926, 41.007)
    # Work across the diagonal on top. Turn the screws as they seat.
    for n, bolt in enumerate([260, 263, 261, 262]):
        show = 41.101 + n * 0.085
        motion.add(bolt, show, 18, show + 0.025, show + 0.054, fade=0.012)
        motion.move(bolt, 4, show + 0.054, show + 0.076)
        motion.spin(bolt, 3, show + 0.054, show + 0.076, 2)
    for bolt, show in [(268, 41.546), (269, 41.64)]:
        motion.add(bolt, show, (0, -23, 0), show + 0.026, show + 0.06, fade=0.012)
        motion.move(bolt, (0, -4, 0), show + 0.06, show + 0.086)
        motion.spin(bolt, 2, show + 0.06, show + 0.086, -2)
