"""World-space camera keyframes and smooth transitions for the assembly film."""

from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from hardware.blender.animation import timeline, timing
from hardware.blender.animation.corners import FLIP, RETURN, at
from hardware.blender.animation.shots import (
    Keyframe,
    ShotList,
    Vector,
    finishing,
    frame,
    gantry,
)
from hardware.blender.parts import CAMERA_LEAD

Array = NDArray[np.float64]

# Look down from the front-left whenever the camera pulls back.
OVERVIEW = (-24, 32)
MARGIN = 1.14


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


def glide(time: Array, start: float, end: float) -> Array:
    """Ease to and from rest with a cruising speed of 1.25 times the mean."""
    x = np.clip((time - start) / (end - start), 0.0, 1.0)
    return x * x * (3 - 2 * x + 4 * (0.5 - x) * (1 - x) ** 2)


def move(a: Array, b: Array, progress: Array, anchor: Vector | None = None) -> Array:
    """Interpolate angles and log zoom, optionally tracking a point on screen."""
    z = progress[:, None]
    shot = a + (b - a) * z
    height = a[3] * (b[3] / a[3]) ** z
    shot[:, 3] = height[:, 0]
    if anchor is not None:
        focus = np.asarray(anchor)
        start = basis(*a[4:]) @ (focus - a[:3]) / a[3]
        stop = basis(*b[4:]) @ (focus - b[:3]) / b[3]
        offset = start + (stop - start) * z
        rotation = basis(*shot[:, 4:].T)
        shot[:, :3] = focus - height * np.einsum("ni,nij->nj", offset, rotation)
    elif a[3] != b[3]:
        # Pan in proportion to the visible distance at each zoom level.
        travel = (height - a[3]) / (b[3] - a[3])
        shot[:, :3] = a[:3] + (b[:3] - a[:3]) * travel
    return shot


def views(params: Array, flip: Array | None = None) -> NDArray[np.float32]:
    """Pack the camera axes, centre and orthographic height for Blender."""
    rotation = basis(*params[:, 4:].T)
    if flip is not None:
        # Rotating the camera axes turns the entire frame as one rigid body.
        angle = np.pi * flip[:, None]
        c, s = np.cos(angle), np.sin(angle)
        x, z = rotation[:, :, 0], rotation[:, :, 2]
        x[:], z[:] = x * c - z * s, z * c + x * s
    return np.column_stack((rotation.reshape(-1, 9), params[:, :4])).astype("f")


def _keyframes(time: Array, bounds: Array) -> list[Keyframe]:
    """Combine chapter cues and frame the visible parts at each overview."""
    shots = ShotList()
    frame.add_to(shots, manual_frame_angles())
    gantry.add_to(shots)
    finishing.add_to(shots)

    # Sample only those poses needed to frame the wide views.
    indices = time.searchsorted([shot.fit for shot in shots.overviews])
    states = timeline.poses(time[indices], bounds)
    rotation = basis(*OVERVIEW)
    centers = bounds.mean(axis=1)
    half_sizes = (bounds[:, 1] - bounds[:, 0]) / 2
    extents = half_sizes @ abs(rotation.T)
    for shot, state in zip(shots.overviews, states, strict=True):
        visible = state[:, 4] > 0.02
        # The curved webcam lead's bounding box adds empty space above the machine.
        visible[CAMERA_LEAD] = False
        projected = (centers[visible] + state[visible, 1:4]) @ rotation.T
        extent = extents[visible]
        lower = (projected - extent).min(axis=0)
        upper = (projected + extent).max(axis=0)
        width, height, _depth = upper - lower
        shots.view(
            shot.start,
            0.5 * (upper + lower) @ rotation,
            MARGIN * max(height, width * 9 / 16),
            *OVERVIEW,
            shot.end,
            anchor=shot.anchor,
        )

    keys = sorted(shots.keys, key=lambda key: key.time)
    # Cross the rear of the holder by the short arc through ±180 degrees.
    azimuths = np.unwrap([key.pose[4] for key in keys], period=360)
    for key, angle in zip(keys, azimuths, strict=True):
        key.pose[4] = angle
    return keys


def cameras(time: Array, bounds: Array) -> NDArray[np.float32]:
    """Interpolate one continuous camera track before slicing it into chapters."""
    keys = _keyframes(time, bounds)
    # The assembly clock changes speed within shots. Locate each cue once
    # on the playback clock so the camera glides evenly between cues.
    frames = np.arange(len(time), dtype=float)

    def progress(start: float, end: float, *, span: slice = slice(None)) -> Array:
        first, last = np.interp([start, end], time, frames)
        return glide(frames[span], first, last)

    params = np.empty((len(time), 7))
    for (t0, a, anchor), (t1, b, _) in pairwise(keys):
        assert t0 < t1, t0
        span = slice(*time.searchsorted([t0, t1]))
        if a is b:
            # Never blend a neighbouring camera move into an insertion.
            params[span] = a
        elif (t0, t1) == timing.RAIL_TRANSFER:
            # The rails and the camera travel together in world space.
            z = timing.ease(time[span], t0, t1)
            params[span] = a + (b - a) * z[:, None]
        else:
            params[span] = move(a, b, progress(t0, t1, span=span), anchor)

    feet = progress(*map(at, FLIP)) - progress(*map(at, RETURN))
    bed = progress(44.967, 45.164) - progress(45.884, 45.999)
    return views(params, feet + bed)
