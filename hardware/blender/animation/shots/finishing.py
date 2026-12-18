"""Chapters 19–23. Fit the phone bed, controller, wiring and camera."""

from hardware.blender.animation.shots import ShotList


def add_to(shots: ShotList) -> None:
    view, wide = shots.view, shots.wide

    # 19. Start on the assembled frame. Make room for the loose beams as
    # they appear, then hold the first end for both the screw and its nut.
    wide(41.95, 41.982)
    beam_end = (-105, -463, -55)
    wide(42.038, 42.087, fit=42.1, anchor=beam_end)
    view(42.238, (-99, -463, -58), 78, 21, 13, 42.515, anchor=beam_end)
    view(42.611, (0, -413, -58), 163, 9, 31, 42.918)
    # Keep the hanging nut visible below the ear. Follow it into the slot.
    upper_nut = (-51, -463, 21)
    view(42.97, (0, -413, -9), 199, 5, 31, 43.063, anchor=upper_nut)
    view(43.185, (-47, -463, 21), 55, -1, 18, 43.526, anchor=upper_nut)
    lower_nut = (-51, -463, -49)
    view(43.653, (0, -413, -5), 184, -3, 28, 44.055, anchor=lower_nut)
    view(44.337, (-48, -463, -39), 59, -32, 15, 44.5, anchor=lower_nut)
    view(44.623, (0, -413, -48), 166, -12, 43, 44.815, anchor=(0, -413, -49))
    # Turn the frame and bed together. Watch the near beam enter the rail
    # before backing out to show all four screw heads on the underside.
    view(44.963, (0, -162, 0), 634, 5, 36, 45.175)
    rail_slot = (105, -70, 15)
    view(45.333, (0, -24, -12), 230, 14, 27, anchor=rail_slot)
    view(45.455, (101, -70, 4), 73, 16, 19, 45.62, anchor=rail_slot)
    view(45.713, (0, -20, 16), 218, 14, 36, 45.835)
    view(45.884, (0, 0, 53), 380, 5, 39)
    view(45.941, (0, 0, 53), 455, -4, 41)

    # 20 starts on the upright frame at the end of 19. Round the motor
    # end, show the countersinks first and then the tips behind the rib.
    wide(46.007, 46.959, anchor=(0, 172.5, 52))
    view(47.064, (0, 69, 54), 354, 54, 31, 47.107, anchor=(0, 291, 52))
    view(47.19, (0, 296, 43), 78, 111, 9, 47.375, anchor=(0, 291, 42))
    view(47.44, (0, 286, 43), 76, 60, 14, 47.585, anchor=(0, 286, 42))
    view(47.652, (0, 229, 56), 144, 94, 12, 47.67)
    view(47.794, (0, 176, 61), 131, 112, 14, 47.881, anchor=(0, 175, 99))
    # Look behind the standoffs, above and below the beam. Pull back
    # around the end of the beam to show the board approach from outside.
    view(47.979, (0, 171, 100), 65, 37, 21, 48.116, anchor=(0, 175, 101))
    standoff = (0, 175, 21)
    view(48.155, (0, 173, 61), 102, 34, 2, anchor=standoff)
    view(48.191, (0, 174, 18), 62, 29, -16, 48.338, anchor=standoff)
    view(48.417, (0, 177, 55), 177, 84, 7, anchor=(0, 175, 62))
    view(48.491, (0, 249, 62), 140, 137, 12, 48.511, anchor=(-12, 287, 82))
    # Show the pins and both socket rows in profile. Turn toward the
    # chips for the heat sinks, then follow the board to the standoffs.
    pins = (-12, 291, 82)
    view(48.542, (-12, 296, 81), 63, 120, 11, 48.648, anchor=pins)
    view(48.665, (-12, 300, 81), 63, 138, 10, 48.725, anchor=pins)
    view(48.755, (0, 236, 62), 148, 133, 12, 48.761)
    view(48.791, (0, 186, 62), 126, 148, 9, 49.01, anchor=(-65, 224, 47))

    # 21. Hold the screw heads and tips in profile, then follow the holder
    # into the slots beside the board. Look down into the open socket.
    view(49.086, (-65, 249, 52), 88, 116, 14, 49.566, anchor=(-65, 253, 52))
    view(49.637, (-51, 215, 55), 119, 127, 15, 49.645)
    holder = (-65, 177, 86)
    view(49.81, (-56, 177, 55), 94, 145, 17, 49.956, anchor=holder)
    view(50.07, (-65, 177, 89), 53, 133, 31, 50.165, anchor=holder)
    # Show the free tips at the carriage before tracing the leads. Widen
    # to see the whole run, then follow the last turns down to the tie.
    arch = (-29, 83, 121)
    view(50.234, arch, 164, 110, 14, 50.422, anchor=(0, 10.5, 107))
    view(50.483, (-1, 12, 120), 70, 65, 22, 50.511, anchor=(0, 10.5, 98))
    view(50.581, (-30, 86, 123), 156, 126, 13, 50.735, anchor=(-65, 178, 95))
    view(50.789, (-65, 180, 84), 47, 154, 14, 50.873, anchor=(-65, 178, 85))
    view(50.929, arch, 164, 121, 12, 50.99)

    # 22. Look down through the gap beside each motor. Keep the key
    # and socket visible throughout the horizontal insertion.
    motor_b = (73, 130, 42)
    view(51.065, (32, 135, 71), 172, 169, 43, anchor=motor_b)
    view(51.138, (78, 130, 42), 34, 178, 55.5, 51.39, anchor=motor_b)
    board_b = (-27, 191, 93)
    view(51.555, (16, 165, 43), 148, 177, 10, 51.65, anchor=board_b)
    view(51.761, (-27, 198, 90), 41, 216, 12, 51.91, anchor=board_b)
    # Pull back enough to identify the other motor, then repeat the route.
    motor_a = (-73, 130, 38)
    view(51.986, (-48, 160, 68), 122, 184, 33, anchor=motor_a)
    view(52.061, (-78, 130, 38), 34, 184, 58.5, 52.235, anchor=motor_a)
    board_a = (-27, 191, 79.5)
    view(52.343, (-49, 167, 42), 140, 182, 10, 52.393, anchor=board_a)
    view(52.503, (-27, 198, 84), 45, 216, 12, 52.653, anchor=board_a)
    # Include the tie at the holder until both red wires reach the block.
    terminal = (6, 188, 107)
    view(52.782, (-30, 191, 95), 104, 174, 18, 53.165, anchor=terminal)
    view(53.26, (6, 189, 108), 38, 168, 39, 53.46, anchor=terminal)
    # Look past the motor cables at the blue lead leaving the holder.
    # Keep its copper tip against the dark rail, clear of the cut end.
    view(53.585, (-81, 198, 59), 46, 193, 13, 53.823, anchor=(-65, 181, 68))
    view(53.965, arch, 164, 121, 12, 54.034, anchor=arch)

    # 23. First see up under the tripod stud, then above the angle bracket
    # for the nut. Keep the base of the arm visible as its socket seats.
    wide(54.072, 54.086, fit=54.118, anchor=(420, -25, 43))
    view(54.118, (419, -25, 31), 65, 38, -19, 54.1691, anchor=(420, -25, 47))
    view(54.19325, (414, -25, 45), 72, 21, 17, 54.2839, anchor=(405, -25, 32))
    # Round the vertical leg to see the M5 tip and the loose T-nut.
    view(54.30525, (411, -25, 38), 59, -23, 9, 54.349, anchor=(420, -25, 48))
    bracket = (420, -25, 58)
    view(54.412, (385, -25, 134), 286, 2, 7, 54.468, anchor=bracket)
    view(54.5345, (420, -25, 53), 86, 16, -9, 54.62725, anchor=bracket)
    # Follow the arm to its free end. Keep the camera socket and the
    # exposed threads in profile until they meet, then show the lens.
    view(54.7018, (382, -25, 126), 236, 9, 9, anchor=(312, -25, 214))
    socket = (314, -25, 216)
    view(54.7795, (280, -25, 213), 105, 34, -8, 54.8845, anchor=socket)
    view(54.9496, (298, -25, 212), 91, 23, -32, 54.993, anchor=socket)

    # Track the assembled bracket to the lower outside slot, then
    # show the camera above the bed before routing the USB cable.
    wide(55.063, 55.101)
    mount = (115, -25, 32)
    view(55.208, (198, -25, 94), 241, 32, 24, anchor=mount)
    view(55.294, (133, -25, 40), 78, 14, 10, 55.495, anchor=mount)
    view(55.569, (35, -12, 126), 312, 38, 39, anchor=(15, -25, 220))
    view(55.624, (50, -18, 209), 144, 87, 14, 55.663)
    # Follow the cable from the two ties to the plug before the last orbit.
    view(55.739, (111, -20, 137), 123, 84, 0, 55.768, anchor=(125, -18, 106))
    view(55.811, (128, 52, 49), 195, 56, 30, 55.83, anchor=(125, 56, 24))
    wide(55.895, 56.01, fit=55.925)
