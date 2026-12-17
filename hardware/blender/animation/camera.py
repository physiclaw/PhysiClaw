"""World-space camera keyframes and smooth transitions for the assembly film."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation import finishing, middle
from hardware.blender.animation.corners import (
    FLIP,
    FOOT,
    PLATE,
    RETURN,
    at,
)

Array = NDArray[np.float64]
Vector = tuple[float, float, float]
Shots = Callable[[Array, Array], NDArray[np.float32]]
FRAME_HOLD = 3.866


def basis(
    azimuth: Array | float, elevation: Array | float, roll: Array | float = 0
) -> Array:
    """Camera right, down and viewing axes, one matrix per frame."""
    a, b = np.deg2rad(azimuth), np.deg2rad(elevation)
    r = np.deg2rad(roll)[..., None]
    right = np.stack([np.cos(a), np.sin(a), 0 * b], -1)
    down = np.stack([np.sin(a) * np.sin(b), -np.cos(a) * np.sin(b), -np.cos(b)], -1)
    eye = np.stack([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)], -1)
    return np.stack(
        [
            right * np.cos(r) - down * np.sin(r),
            right * np.sin(r) + down * np.cos(r),
            eye,
        ],
        -2,
    )


def manual_frame_angles() -> Vector:
    """Map the manual's upright CAD frame to the horizontal workbench."""
    # MAIN_FRAME_VIEW in hardware/assembly/projection.py. In the video,
    # CAD +Z points along the rails (+Y) and CAD -Y points up (+Z).
    from hardware.assembly.projection import MAIN_FRAME_VIEW as view

    cad = basis(view.azimuth, view.elevation, view.roll)
    right, down, eye = cad[:, [0, 2, 1]] * [1, 1, -1]
    az = np.rad2deg(np.arctan2(eye[0], -eye[1]))
    el = np.rad2deg(np.arcsin(eye[2]))
    level = basis(az, el)[0]
    roll = np.rad2deg(np.arctan2(down @ level, right @ level))
    return float(az), float(el), float(roll)


def cameras(time: Array, bounds: Array, poses: Shots) -> NDArray[np.float32]:
    """Keep transitions independent of the frame range being rendered."""
    keys: dict[float, Array] = {}
    wide_shots: list[tuple[float, float, float, float, float, float]] = []

    def k(
        t: float,
        c: Vector | Array,
        h: float,
        az: float,
        el: float,
        end: float | None = None,
        *,
        roll: float = 0,
    ) -> None:
        assert t not in keys, t
        keys[t] = np.array([*c, h, az, el, roll], float)
        if end is not None:
            keys[end] = keys[t]

    def wide(
        t: float,
        end: float,
        az: float,
        el: float,
        m: float = 1.14,
        at: float | None = None,
    ) -> None:
        wide_shots.append((t, end, az, el, m, at or (t + end) * 0.5))

    # Look along the slot to see the T-nut shoulders. Keep the entry point in
    # sight on the way in and out, holding still for each nut's travel.
    k(2, (0, 0, 42), 302, -18, 32, 2.041)
    k(2.19, (-170, -171, 58.5), 36, -39, 23, 2.393)
    k(2.553, (0, -20, 50), 316, 0, 37, 2.785)
    k(2.875, (0, 143, 50), 214, 0, 58, 3.176)
    # Follow the loaded beam to its left end. Show both matching faces
    # before they meet, then lean in with the rail to watch the screw seats.
    k(3.30, (-137, 157, 42), 97, -39, 25, 3.319)
    k(3.42, (-129, 160, 42), 66, -52, 21, 3.555)
    # Keep all four corners in sight for the counterclockwise sequence.
    k(3.624, (0, 0, 42), 338, -21, 37, 3.713)
    # Finish on the manual's direction reference, centred on the seated rails.
    az, el, roll = manual_frame_angles()
    k(3.767, (0, 0, 42), 389, az, el, FRAME_HOLD, roll=roll)
    # Come down to the left of the frame. Look underneath only after
    # showing the screws going into the two holes from the other side.
    k(at(10), (0, 0, 42), 389, az, el, roll=roll)
    k(at(58), (*PLATE[:2], 111), 44, -17, 33, at(107))
    k(at(142), (*PLATE[:2], 95), 42, 12, -18, at(167))
    k(at(196), (*PLATE[:2], 99), 33, -6, -46, at(226))
    k(at(278), (-42, 0, 50), 357, -13, 44, at(300))
    k(at(335), (-95, 162.5, 74), 62, -19, 12, at(350))
    k(at(372), (-95, 162.5, 61), 49, -21, 39, at(399))
    k(at(444), (0, 0, 50), 350, -16, 38, at(FLIP[0]))
    # Give the frame room to swing around its long axis. Keep the same
    # screen direction for the motor end, even when the feet face us.
    k(at(550), (0, 0, 43), 464, -13, 41)
    k(at(FLIP[1]), (0, 0, 42), 365, -13, 44, at(588))
    k(at(629), (*FOOT[:2], -55), 64, -7, 31, at(646))
    k(at(689), FOOT, 34, -7, 73, at(696))
    k(at(734), (*FOOT[:2], -32), 55, -8, -21, at(763))
    k(at(805), (56, 0, 35), 365, -13, 44, at(817))
    k(at(851), (105, -162.5, 5), 74, -24, 20, at(863))
    k(at(888), (105, -162.5, 12), 49, -18, 76, at(896))
    k(at(928), (0, 0, 26), 378, -16, 40, at(RETURN[0]))
    k(at(1024), (0, 0, 32), 465, -16, 34)
    wide(at(RETURN[1]), 6.086, -16, 26, 1.14, 6.059)
    # Pin each landmark to a smooth path on screen as magnification changes.
    # Otherwise it can sweep past the edge of the shot during a dolly.
    anchors: dict[float, Vector] = {
        2.041: (-170, -172.5, 59),
        2.393: (-170, -172.5, 59),
        2.785: (0, 162.5, 62),
        3.176: (-95, 162.5, 42),
        3.319: (-115, 162.5, 42),
        3.555: (-115, 162.5, 42),
        3.713: (0, 0, 42),
        at(10): PLATE,
        at(107): PLATE,
        at(167): PLATE,
        at(226): PLATE,
        at(300): (-95, 162.5, 78),
        at(350): (-95, 162.5, 64),
        at(399): (-95, 162.5, 64),
        at(588): FOOT,
        at(646): FOOT,
        at(696): FOOT,
        at(763): FOOT,
        at(817): (105, -162.5, 3),
        at(863): (105, -162.5, 12),
        at(896): (105, -162.5, 11),
    }
    # Rear corners
    # Look down into the empty top pocket first, then lower the line
    # of sight to show both side openings and the order of the shims.
    for side, t in [(-1, 6), (1, 9)]:
        x = side * 295
        k(
            t + (0.23 if side == -1 else 0.18),
            (x, 130, 204),
            66,
            side * 41,
            49,
            t + (0.528 if side == -1 else 0.288),
        )
        k(
            t + (0.63 if side == -1 else 0.318),
            (x, 130, 197),
            54,
            side * 61,
            22,
            6.905 if side == -1 else 9.414,
        )
        anchors[t + (0.528 if side == -1 else 0.288)] = (x, 130, 194)
    # Settle on the first shim, then make room for the long shoulder screw.
    anchors[6.905] = (-295, 139, 202)
    k(6.992, (-295, 133, 212), 69, -67, 18, 7.1)
    k(7.33, (-295, 133, 226), 97, -68, 18, 7.46)
    k(7.592, (-295, 128, 221), 85, -67, 19, 7.771)
    anchors[9.414] = (295, 139, 202)
    k(9.44, (295, 133, 206), 69, 67, 18, 9.493)
    k(9.623, (295, 133, 223), 104, 68, 18, 9.677)
    k(9.715, (295, 128, 220), 93, 67, 19, 9.874)
    k(9.924, (295, 131, 203), 63, 65, 10, 9.945)
    # Frame the staged block together with the destination, then follow
    # the final vertical seating. Keep the two screw entrances separated.
    for side, t in [(-1, 8), (1, 10)]:
        x = side * 105
        wide(t + 0.031, t + 0.123, side * 31, 33, 1.12, t + 0.08)
        anchors[t + 0.123] = (x, 130, 73)
        k(t + 0.335, (x, 134, 139), 207, side * 46, 32)
        # Look across the edge of the loose bracket so both screw tips
        # and the T-nut stay visible, then follow it onto the rail.
        k(t + 0.451, (x, 143, 79), 91, side * 44, 43, t + 0.47)
        anchors[t + 0.47] = (side * 115, 131, 68)
        follow = t + (0.77 if side == -1 else 0.785)
        k(t + 0.552, (side * 151, 130.5, 66), 67, side * 14, 12, follow)
        k(t + 0.867, (side * 124, 131, 67), 94, side * 54, 17, t + 0.881)
        anchors[t + 0.881] = (x, 131, 70)
    wide(9.011, 9.043, -14, 38, 1.13, 9.002)
    wide(11.01, 11.043, 16, 40, 1.12, 11.0)
    # Front idlers. Look into the mounting slot, swing to the side for
    # the square nut, then pull back to show the whole shoulder screw.
    k(11.115, (0, -310, 95), 282, 0, 34)
    for side, start in [(-1, 11.172), (1, 11.70)]:
        x = side * 56
        k(start, (x, -472, 109), 64, side * 28, 43, start + 0.042)
        k(start + 0.063, (x, -465, 101), 51, side * 54, 21, start + 0.102)
        k(start + 0.122, (x, -471, 109), 61, side * 29, 32, start + 0.154)
    k(11.378, (-56, -471, 122), 82, -26, 32, 11.432)
    k(11.952, (56, -471, 130), 101, 24, 32, 12.01)
    # Follow each block to its corner and show the gap to the plate.
    for side, depart, arrive, seat, hold in [
        (-1, 11.48, 11.55, 11.60, 11.625),
        (1, 12.153, 12.285, 12.376, None),
    ]:
        k(depart, (side * 80, -310, 95), 268, side * 14, 32)
        k(arrive, (side * 105, -144, 102), 116, side * 24, 36)
        k(seat, (side * 105, -147, 79), 73, side * 25, 45, hold)
    k(11.661, (0, -310, 95), 282, 0, 34)
    # Pull straight back from the seated right idler for the spin check.
    anchors[12.376] = (105, -147, 79)
    wide(12.63, 13.052, -18, 40)
    wide(15.013, 15.054, 6, 41)
    # Mirror the motor shots. Motor B sits 4 mm higher on its spacers.
    for side, t, dz in [(-1, 13, 0), (1, 15, 4)]:
        # Show the outward connector, then look down on all four screws.
        x = side * 100
        k(t + 0.127, (side * 90, 238, 130 + dz), 282, side * 38, 38)
        k(t + 0.205, (x, 299, 165 + dz), 109, side * 62, 21, t + 0.315)
        k(t + 0.408, (x, 298, 161 + dz), 94, side * 12, 49, t + 0.756)
        k(t + 0.812, (x, 296, 168 + dz), 72, side * 15, 39, t + 0.992)
        # Seat the spacers over the two nuts, then follow the motor down.
        x = side * 52
        k(t + 1.047, (side * 75, 222, 125 + dz), 255, side * 35, 37)
        k(t + 1.119, (x, 162, 78 + dz / 2), 73, side * 30, 39, t + 1.327)
        k(t + 1.39, (side * 75, 222, 125 + dz), 295, side * 35, 37)
        k(t + 1.51, (x, 145, 114 + dz), 183, side * 36, 27)
    k(14.65, (-52, 141, 70), 119, -36, 44, 14.875)
    # Keep the right mount in focus through the cut to the pulleys.
    k(16.65, (51, 143, 71), 119, 30, 42, 16.859)
    anchors[16.859] = (51, 153, 69)
    wide(17.019, 17.07, 16, 41, 1.12, 17.2)
    # Follow the left pulley down, keeping both set screws in view.
    k(17.17, (-52, 130, 99), 78, 48, 22, 17.23)
    k(17.35, (-50, 129, 81), 35, 61, 13, 17.51)
    k(17.625, (-50, 129, 81), 35, 26, 13, 17.686)
    k(17.75, (0, 130, 92), 112, 4, 31)
    k(17.81, (52, 130, 106), 78, -44, 22, 17.87)
    # Stay close on Motor B's gap while circling to the far set screw.
    k(17.96, (52, 130, 88), 35, -38, 12, 17.996)
    k(18.34, (50, 132, 89), 35, -119, 13, 18.475)
    k(18.59, (50, 132, 89), 35, -154, 13, 18.637)
    # Pull straight through the last pulley view into the rail shot.
    k(18.788, (51, 133, 87), 53, -116, 29)
    anchors[18.788] = (52, 130, 85)
    middle.shots(k, wide, anchors)
    finishing.shots(k, wide, anchors)

    # Sample only those poses needed to frame the wide views.
    indices = time.searchsorted([shot[-1] for shot in wide_shots])
    frames = poses(time[indices], bounds)
    for (start, end, yaw, pitch, margin, _), state in zip(
        wide_shots, frames, strict=True
    ):
        rotation = basis(np.asarray(yaw), np.asarray(pitch))
        visible = state[:, 4] > 0.02
        low, high = bounds[visible, 0], bounds[visible, 1]
        centers = (high + low) * 0.5 + state[visible, 1:4]
        extent = (high - low) * 0.5
        lower = (centers @ rotation.T - extent @ abs(rotation.T)).min(axis=0)
        upper = (centers @ rotation.T + extent @ abs(rotation.T)).max(axis=0)
        width, height, _depth = upper - lower
        k(
            start,
            0.5 * (upper + lower) @ rotation,
            margin * max(height, width * 9 / 16),
            yaw,
            pitch,
            end,
        )
    # Smoothly ease between poses. Interpolate positions in world space.
    ordered = sorted(keys.items())
    # Cross the rear of the holder by the short arc through ±180 degrees.
    azimuths = np.unwrap([pose[4] for _, pose in ordered], period=360)
    for (_, pose), angle in zip(ordered, azimuths, strict=True):
        pose[4] = angle
    params = np.zeros((len(time), 7))
    for (t0, a), (t1, b) in zip(ordered, ordered[1:], strict=False):
        ids = (time >= t0) & (time < t1)
        z = (time[ids, None] - t0) / (t1 - t0)
        if t0 in anchors:
            # Ease into a steadier middle speed on the long approaches.
            # The peak rate is 1.25 times the mean with zero speed at rest.
            z = z * z * (3 - 2 * z + 4 * (0.5 - z) * (1 - z) ** 2)
        else:
            z = z * z * (3 - 2 * z)
        params[ids] = a + (b - a) * z
        if t0 in anchors:
            focus = np.asarray(anchors[t0])
            start = basis(*a[4:]) @ (focus - a[:3]) / a[3]
            stop = basis(*b[4:]) @ (focus - b[:3]) / b[3]
            offset = start + (stop - start) * z
            height = a[3] * (b[3] / a[3]) ** z
            rotation = basis(*params[ids, 4:].T)
            params[ids, :3] = focus - height * np.einsum("ni,nij->nj", offset, rotation)
            params[ids, 3] = height[:, 0]
    # Dampen changes in angular acceleration at keyframe joins.
    radius = 9
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / 3.1) ** 2)
    kernel /= kernel.sum()
    # The short opening shots have their own eased stops. Keep them exact
    # so the rail is stationary even on the first and last insertion frames.
    smooth = time >= at(0)
    # The camera already eases in sync with the loaded rails. Keep that
    # motion exact so the camera cannot start early or trail the rails.
    start, end = time.searchsorted(middle.RAIL_TRANSFER)
    smooth[start - radius : end + radius] = False
    for q in range(params.shape[1]):
        padded = np.pad(params[:, q], radius, "edge")
        params[smooth, q] = np.convolve(padded, kernel, "valid")[smooth]
    rotations = basis(*params[:, 4:].T)

    # In an orthographic view, rotating the camera axes around the frame
    # centre gives a rigid flip without moving every bolt independently.
    feet = middle.ease(time, *map(at, FLIP)) - middle.ease(time, *map(at, RETURN))
    bed = middle.ease(time, 44.967, 45.164) - middle.ease(time, 45.884, 45.999)
    angle = np.pi * (feet + bed)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    axis_x, axis_z = rotations[:, :, 0].copy(), rotations[:, :, 2].copy()
    rotations[:, :, 0] = axis_x * c - axis_z * s
    rotations[:, :, 2] = axis_z * c + axis_x * s
    # Camera basis, centre and orthographic height, in shot order.
    return np.column_stack((rotations.reshape(len(time), 9), params[:, :4])).astype("f")
