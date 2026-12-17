"""Camera choreography for the bed through the camera mount.

Time is the fractional assembly step in the chapter keys, in the same coordinates
as the rest of the film. All distances are in workbench millimetres.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Vector = tuple[float, float, float]


def shots(
    k: Callable[..., None],
    wide: Callable[..., None],
    anchors: dict[float, Vector],
) -> None:
    """Hold the work still on screen as the small hardware goes home."""
    # 19. Hold the first beam end in view for both the screw and its nut.
    wide(42.037, 42.074, 13, 29, 1.1, 42.1)
    k(42.238, (-99, -463, -58), 78, 21, 13, 42.515)
    k(42.611, (0, -413, -58), 163, 9, 31, 42.918)
    # Keep the hanging nut visible below the ear. Follow it into the slot.
    k(42.97, (0, -413, -9), 199, 5, 31, 43.063)
    k(43.185, (-47, -463, 21), 55, -1, 18, 43.526)
    k(43.653, (0, -413, -5), 184, -3, 28, 44.055)
    k(44.337, (-48, -463, -39), 59, -32, 15, 44.5)
    k(44.623, (0, -413, -48), 166, -12, 43, 44.815)
    # Turn the frame and bed together. Watch the near beam enter the rail
    # before backing out to show all four screw heads on the underside.
    k(44.963, (0, -162, 0), 634, 5, 36, 45.175)
    k(45.333, (0, -24, -12), 230, 14, 27)
    k(45.455, (101, -70, 4), 73, 16, 19, 45.62)
    k(45.713, (0, -20, 16), 218, 14, 36, 45.835)
    k(45.884, (0, 0, 53), 380, 5, 39)
    k(45.941, (0, 0, 53), 455, -4, 41)

    # 20 starts on the upright frame at the end of 19. Round the motor
    # end, show the countersinks first and then the tips behind the rib.
    k(46.007, (4.974, 33.582, 67.757), 476.059, -9, 47, 46.959)
    k(47.064, (0, 69, 54), 354, 54, 31, 47.107)
    k(47.19, (0, 296, 43), 78, 111, 9, 47.375)
    k(47.44, (0, 286, 43), 76, 60, 14, 47.585)
    k(47.652, (0, 229, 56), 144, 94, 12, 47.67)
    k(47.794, (0, 176, 61), 131, 112, 14, 47.881)
    # Look behind the standoffs, above and below the beam. Pull back
    # around the end of the beam to show the board approach from outside.
    k(47.979, (0, 171, 100), 65, 37, 21, 48.116)
    k(48.155, (0, 173, 61), 156, 38, 2)
    k(48.191, (0, 174, 18), 62, 29, -16, 48.338)
    k(48.417, (0, 177, 55), 186, 90, 7)
    k(48.491, (0, 249, 62), 140, 137, 12, 48.511)
    # Show the pins and both socket rows in profile. Turn toward the
    # chips for the heat sinks, then follow the board to the standoffs.
    k(48.542, (-12, 296, 81), 63, 120, 11, 48.648)
    k(48.665, (-12, 300, 81), 63, 138, 10, 48.725)
    k(48.755, (0, 236, 62), 148, 133, 12, 48.761)
    k(48.791, (0, 186, 62), 126, 148, 9, 49.01)

    # 21. Hold the screw heads and tips in profile, then follow the holder
    # into the slots beside the board. Look down into the open socket.
    k(49.086, (-65, 249, 52), 88, 116, 14, 49.566)
    k(49.637, (-51, 215, 55), 119, 127, 15, 49.645)
    k(49.81, (-56, 177, 55), 94, 145, 17, 49.956)
    k(50.07, (-65, 177, 89), 53, 133, 31, 50.165)
    # Show the free tips at the carriage before tracing the leads. Widen
    # to see the whole run, then follow the last turns down to the tie.
    arch = (-29, 83, 121)
    k(50.234, arch, 164, 110, 14, 50.435)
    k(50.492, (-1, 12, 120), 66, 65, 22, 50.511)
    k(50.581, (-30, 86, 123), 156, 126, 13, 50.735)
    k(50.789, (-65, 180, 84), 47, 154, 14, 50.873)
    k(50.929, arch, 164, 121, 12, 50.99)

    # 22. Look down through the gap beside each motor. Keep the key
    # and socket visible throughout the horizontal insertion.
    k(51.065, (32, 135, 71), 172, 169, 43)
    k(51.138, (78, 130, 42), 34, 178, 55.5, 51.45)
    k(51.555, (16, 165, 43), 148, 177, 10, 51.65)
    k(51.761, (-27, 198, 90), 41, 216, 12, 51.91)
    # Pull back enough to identify the other motor, then repeat the route.
    k(51.986, (-48, 160, 68), 122, 184, 33)
    k(52.061, (-78, 130, 38), 34, 184, 58.5, 52.225)
    k(52.343, (-49, 167, 42), 140, 182, 10, 52.393)
    k(52.503, (-27, 198, 84), 45, 216, 12, 52.653)
    # Include the tie at the holder until both red wires reach the block.
    k(52.782, (-30, 191, 95), 104, 174, 18, 53.165)
    k(53.26, (6, 189, 108), 38, 168, 39, 53.46)
    # Look past the motor cables at the blue lead leaving the holder.
    # Keep its copper tip against the dark rail, clear of the cut end.
    k(53.585, (-81, 198, 59), 46, 193, 13, 53.823)
    k(53.965, arch, 164, 121, 12, 54.048)

    # 23. First see up under the tripod stud, then above the angle bracket
    # for the nut. Keep the base of the arm visible as its socket seats.
    wide(54.071, 54.086, 60, 25, 1.12, 54.118)
    k(54.118, (419, -25, 31), 65, 38, -19, 54.1691)
    k(54.19325, (414, -25, 45), 72, 21, 17, 54.2839)
    # Round the vertical leg to see the M5 tip and the loose T-nut.
    k(54.30525, (411, -25, 38), 59, -23, 9, 54.349)
    k(54.412, (385, -25, 134), 286, 2, 7, 54.468)
    k(54.5345, (420, -25, 53), 86, 16, -9, 54.62725)
    # Follow the arm to its free end. Keep the camera socket and the
    # exposed threads in profile until they meet, then show the lens.
    k(54.7018, (382, -25, 126), 236, 9, 9)
    k(54.7795, (280, -25, 213), 105, 34, -8, 54.8845)
    k(54.9496, (298, -25, 212), 91, 23, -32, 54.993)

    # Track the assembled bracket to the lower outside slot, then
    # show the camera above the bed before routing the USB cable.
    wide(55.063, 55.101, 25, 34, 1.13)
    k(55.208, (198, -25, 94), 241, 32, 24)
    k(55.294, (133, -25, 40), 78, 14, 10, 55.495)
    k(55.569, (35, -12, 126), 312, 38, 39)
    k(55.624, (50, -18, 209), 144, 87, 14, 55.663)
    # Keep the lead in profile through both ties, then ease back to the
    # normal working-side view of the assembled machine.
    k(55.739, (111, -20, 137), 123, 84, 0, 55.79)
    overview = (22, 34, 1.155)
    wide(55.895, 56.01, *overview, 55.925)

    # Keep each point of contact on a smooth path through changes of scale.
    anchors.update(
        {
            42.074: (-105, -463, -55),
            42.515: (-105, -463, -55),
            43.063: (-51, -463, 21),
            43.526: (-51, -463, 21),
            44.055: (-51, -463, -49),
            44.5: (-51, -463, -49),
            44.815: (0, -413, -49),
            45.333: (105, -70, 15),
            45.62: (105, -70, 15),
            46.959: (0, 172.5, 52),
            47.107: (0, 291, 52),
            47.375: (0, 291, 42),
            47.585: (0, 286, 42),
            47.881: (0, 175, 99),
            48.116: (0, 175, 101),
            48.155: (0, 175, 21),
            48.338: (0, 175, 21),
            48.417: (0, 175, 62),
            48.511: (-12, 287, 82),
            48.648: (-12, 291, 82),
            48.725: (-12, 291, 82),
            49.01: (-65, 224, 47),
            49.566: (-65, 253, 52),
            49.956: (-65, 177, 86),
            50.165: (-65, 177, 86),
            50.435: (0, 10.5, 107),
            50.511: (0, 10.5, 98),
            50.735: (-65, 178, 95),
            50.873: (-65, 178, 85),
            51.065: (73, 130, 42),
            51.45: (73, 130, 42),
            51.65: (-27, 191, 93),
            51.91: (-27, 191, 93),
            51.986: (-73, 130, 38),
            52.225: (-73, 130, 38),
            52.393: (-27, 191, 79.5),
            52.653: (-27, 191, 79.5),
            53.165: (6, 188, 107),
            53.46: (6, 188, 107),
            53.823: (-65, 181, 68),
            54.048: (-29, 83, 121),
            54.086: (420, -25, 43),
            54.1691: (420, -25, 47),
            54.2839: (405, -25, 32),
            54.349: (420, -25, 48),
            54.468: (420, -25, 58),
            54.62725: (420, -25, 58),
            54.7018: (312, -25, 214),
            54.8845: (314, -25, 216),
            54.993: (314, -25, 216),
            55.208: (115, -25, 32),
            55.495: (115, -25, 32),
            55.569: (15, -25, 220),
            55.79: (109, -25, 127),
        }
    )
