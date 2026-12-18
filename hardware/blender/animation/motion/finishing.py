"""Chapters 19–23. Fit the bed, controller, wiring and webcam."""

import math

import numpy as np

from hardware.blender.animation.motion.tracks import Motion, expand, group
from hardware.blender.parts import CAMERA_LEAD


def phone_bed(motion: Motion) -> None:
    """19. Fasten the bed and lift the crossbeams into the frame."""
    # Preload the two beams from below, then the four bed ears from above.
    # Demonstrate one pair, then reveal the three matching pairs together.
    motion.add([52, 57], 42.038, fade=0.034)
    motion.add(53, 42.255, -26.5, 42.294, 42.367, fade=0.02)
    motion.add(55, 42.384, 14.5, 42.425, 42.496, fade=0.02)
    motion.add([54, 56, 58, 59, 60, 61], 42.655, fade=0.075)
    motion.add(62, 42.982, fade=0.038)
    motion.add(63, 43.211, 19, 43.265, 43.354, fade=0.024)
    motion.add(67, 43.372, -13, 43.418, 43.504, fade=0.024)
    motion.add([64, 65, 66, 68, 69, 70], 43.7, fade=0.106)

    # Keep the countersunk heads flush. Start the nuts on the last 1.65 mm
    # of thread, then take up the extra clearance as they enter the slots.
    motion.move((62, 70), 69, 44.132, 44.421)
    motion.move((67, 70), -1.8, 44.37, 44.421)
    for bolt, start in [(63, 44.438), (64, 44.64), (66, 44.696), (65, 44.752)]:
        motion.move(bolt + 4, -1.55, start, start + 0.051)
        motion.spin(bolt, 3, start, start + 0.051, 2)
        motion.spin(bolt + 4, 3, start, start + 0.025, 0.25)
    motion.travel((52, 70), (0, -393, -71), (45.181, 45.33, 45.563))
    # Keep the button heads against the beams while the loose nuts enter the frame.
    motion.move([55, 56, 60, 61], 2.5, 45.506, 45.563)
    for bolt, start in [(54, 45.578), (59, 45.724), (58, 45.761), (53, 45.798)]:
        motion.move(bolt + 2, 1.95, start, start + 0.035)
        motion.spin(bolt, 3, start, start + 0.035, -2)
        motion.spin(bolt + 2, 3, start, start + 0.018, -0.25)


def controller(motion: Motion) -> None:
    """20. Install the controller bracket and populate the board."""
    # Controller bracket. Seat both flat heads on the standoff side,
    # then start a drop-in nut on each protruding tip behind the rib.
    motion.add(282, 47.075, fade=0.025)
    for bolt, show in [(283, 47.206), (284, 47.295)]:
        motion.add(bolt, show, (0, 30, 0), show + 0.026, show + 0.071, fade=0.013)
    for nut, show in [(285, 47.451), (286, 47.519)]:
        motion.add(nut, show, (0, -17, 0), show + 0.021, show + 0.061, fade=0.012)
    motion.move((282, 286), (0, 114, 0), 47.671, 47.799)
    motion.move([285, 286], (0, -2.4, 0), 47.779, 47.799)
    for bolt, start in [(283, 47.81), (284, 47.846)]:
        motion.move(bolt + 2, (0, -1.95, 0), start, start + 0.031)
        motion.spin(bolt, 2, start, start + 0.031, 2)
        motion.spin(bolt + 2, 2, start, start + 0.016, 0.25)

    # The square recesses face the frame. Below the beam, slide the
    # nuts up the gap behind the plate before pressing them into place.
    for nut, show in [(314, 47.995), (315, 48.056)]:
        motion.add(nut, show, (0, -15, 0), show + 0.021, show + 0.055, fade=0.012)
    for nut, show in [(316, 48.205), (317, 48.268)]:
        motion.add(nut, show, -13, show + 0.019, show + 0.049, fade=0.012)
        motion.move(nut, (0, -1.3, 0), show + 0.049, show + 0.06)

    # Populate the loose PCB first. The top two sockets are X and Y.
    motion.add(287, 48.499, fade=0.006)
    motion.add(324, 48.548, (0, 28, 0), 48.577, 48.599, fade=0.004)
    motion.add(329, 48.605, (0, 28, 0), 48.619, 48.641, fade=0.004)
    for sink, show in [(410, 48.67), (411, 48.698)]:
        motion.add(sink, show, (0, 20, 0), show + 0.008, show + 0.024, fade=0.004)

    # Move the populated board as a unit and fasten opposite corners.
    motion.move([287, 324, 329, 410, 411], (0, 94, 0), 48.761, 48.791)
    for n, bolt in enumerate((310, 313, 311, 312)):
        show = 48.802 + n * 0.03
        motion.add(bolt, show, (0, 20, 0), show + 0.008, show + 0.02, fade=0.005)
        motion.move(bolt, (0, 2.4, 0), show + 0.02, show + 0.029)
        motion.spin(bolt, 2, show + 0.02, show + 0.029, 2)


def tube_holder(motion: Motion) -> None:
    """21. Attach the tube and wrap the leads."""
    # Keep the socket upright and the two nuts loose until both enter the beam.
    motion.add(318, 49.092, fade=0.024)
    for bolt, show in [(320, 49.177), (319, 49.287)]:
        motion.add(bolt, show, (0, 26, 0), show + 0.032, show + 0.093, fade=0.015)
    for nut, show in [(322, 49.409), (321, 49.494)]:
        motion.add(nut, show, (0, -17, 0), show + 0.024, show + 0.068, fade=0.012)
    motion.move((318, 322), (0, 76, 0), 49.645, 49.81)
    motion.move([321, 322], (0, -2.4, 0), 49.788, 49.81)
    for bolt, start in [(320, 49.828), (319, 49.893)]:
        motion.move(bolt + 2, (0, -1.95, 0), start, start + 0.053)
        motion.spin(bolt, 2, start, start + 0.053, 2)
        motion.spin(bolt + 2, 2, start, start + 0.027, 0.25)

    # Seat the fixed end first. Keep the free end above the carriage
    # until both sockets are in view. Wrap only after laying all three leads.
    motion.add(323, 50.084, 48, 50.093, 50.166)
    motion.state[:, 323, 10] = 1 - motion.ramp(50.235, 50.288)
    motion.grow(425, motion.ramp(50.653, 50.773))


def solenoid_leads(motion: Motion) -> None:
    """Track the loose leads from stylus preparation through final wiring."""
    stock = motion.ramp(36.065, 36.10)
    ground = motion.timed(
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
    ground_tail = motion.ramp(53.605, 53.79)
    motion.grow(430, (ground_tail - 0.92) / 0.08)
    wrap = motion.ramp(50.501, 50.637)
    terminals = motion.ramp(52.82, 53.055)
    # Stop at knot 106, about 15 mm past the tie, until the wiring step.
    for i, holder, tie in [
        (426, 0.196, 0.7683133),
        (427, 0.211, 0.7802666),
        (428, 0.229, 0.8535813),
    ]:
        if i == 428:
            length = holder * ground
            tail = np.minimum(ground_tail / 0.92, 1)
        else:
            inlet, delay = (0.263, 0.0) if i == 426 else (0.298, 0.007)
            # Keep a short length at the housing as the loose ends bend
            # towards the inlet. Pause inside the hole for the rear view.
            enter = 0.45 + 0.55 * motion.ramp(38.277 + delay, 38.35 + delay)
            lift = motion.ramp(38.518 + delay, 38.632 + delay)
            length = holder * stock * (inlet * enter + (1 - inlet) * lift)
            tail = terminals
        motion.grow(i, length + (tie - holder) * wrap + (1 - tie) * tail)
    # Fade in both stock leads with the coil before feeding them through.
    motion.state[:, 426:428, 4] = stock[:, None]


def wiring(motion: Motion) -> None:
    """22. Plug in both motor cables and seat the solenoid leads."""
    # Finish the complete B-to-X run before introducing the A-to-Y1 lead.
    for j, side, length, show, start, end, route, arrive, plug in (
        (440, 1, 300, 51.155, 51.25, 51.35, 51.504, 51.716, 51.80),
        (432, -1, 207, 52.074, 52.142, 52.203, 52.287, 52.446, 52.533),
    ):
        motion.add([j, j + 1], show, (side * 8, 0, 0), start, end, fade=0.034)
        motion.add(
            [j + 2, j + 3], arrive - 0.016, (0, 20, 0), plug, plug + 0.067, fade=0.016
        )
        # All four wires start with 9 mm exposed at the motor plug.
        tail = 9 / length
        progress = tail * motion.ramp(show, show + 0.034)
        progress += (1 - tail) * motion.ramp(route, arrive)
        for i in range(j + 4, j + 8):
            motion.state[:, i, 1] = motion.state[:, j, 1]
            motion.state[:, i, 4] = motion.state[:, j, 4]
            motion.state[:, i, 5] = progress
            motion.state[:, i, 9] = motion.state[:, j + 2, 2]

    # Lower both stripped ends into the spindle block together.
    motion.state[:, 426:428, 10] = 7 * (1 - motion.ramp(53.285, 53.39))[:, None]


def webcam(motion: Motion) -> None:
    """23. Install the webcam and route its USB lead."""
    # Build the camera bracket one fastener at a time. Leave the drop-in
    # nut engaged by 3 mm until it turns inside the slot in the next shot.
    motion.add(272, 54.072, fade=0.01)
    motion.add(275, 54.12465, -26, 54.1425, 54.1663, fade=0.008)
    motion.add(276, 54.19535, 20, 54.20935, 54.2335, fade=0.007)
    motion.spin(276, 3, 54.217, 54.2335, 1.12)
    motion.add(273, 54.24295, (22, 0, 0), 54.2566, 54.2811, fade=0.007)
    motion.add(274, 54.3084, (-13, 0, 0), 54.32275, 54.34445, fade=0.007)
    motion.add(277, 54.403, 32, 54.5415, 54.6045, fade=0.021)

    # Bring the socket up to the stud, then turn the whole camera about
    # the bore as it seats. Its lens finishes facing the phone bed.
    motion.add(280, 54.79, (-32, 0, 0), 54.82255, 54.8845, fade=0.018)
    motion.move(280, (-10, 0, 0), 54.8845, 54.9496)
    angle = -math.radians(70) * (1 - motion.ramp(54.8845, 54.9496))
    c, s = np.cos(angle), np.sin(angle)
    pivot = motion.bounds[278].mean(axis=0)
    for i in expand(280):
        _, dy, dz = motion.bounds[i].mean(axis=0) - pivot
        motion.state[:, i, 2] += (c - 1) * dy - s * dz
        motion.state[:, i, 3] += s * dy + (c - 1) * dz
        motion.state[:, i, 6] = angle
        motion.state[:, i, 7] = 1
    # Approach the lower slot from outside. Pause before the last
    # 32 mm of travel so both grooves and the hanging nut are visible.
    assembly = group((272, 277), 280)
    motion.move(assembly, (258, 0, 0), 55.102, 55.233)
    motion.move(assembly, (32, 0, 0), 55.321, 55.392)
    motion.quarter_turn(274, 55.415, 55.446)
    motion.move(274, (-3, 0, 0), 55.446, 55.478)
    motion.spin(273, 1, 55.415, 55.478, 1.5)

    # Secure the USB lead after it has passed both tie positions.
    lead = motion.timed([(55.635, 0), (55.723, 0.5), (55.78, 0.5), (55.828, 1)])
    motion.grow(CAMERA_LEAD, lead)
    motion.add(377, 55.724, fade=0.017)
    motion.add(378, 55.749, fade=0.017)
    motion.add((379, 382), 55.823, fade=0.012)
