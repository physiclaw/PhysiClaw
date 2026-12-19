"""Tessellate the live assembly for Blender in the CAD Python environment."""

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from build123d import Compound, Location
from numpy.typing import NDArray

from hardware.assembly.procedures.camera_40_frame import Camera40Frame
from hardware.assembly.procedures.frame_10_extrusion_tnut import (
    EXT_THICKNESS,
    LONG_LENGTH,
)
from hardware.assembly.procedures.wire_10_tmc2209 import WI10Tmc2209
from hardware.assembly.projection import CADShape
from hardware.blender.parts import CAD_CHANNELS
from hardware.parts.standard.bumper import body_height
from hardware.parts.standard.extrusion_spec import end_tap
from hardware.parts.standard.mgn9h import mount_hole_dia as carriage_hole
from hardware.parts.standard.motor import mount_hole_dia as motor_hole
from hardware.parts.standard.pulley import set_screw_d
from hardware.parts.standard.screw import COMMON
from hardware.parts.standard.solenoid import bottom_rod_radius, groove_pitch
from hardware.parts.standard.tip import m3_hole_dia

_CHILD_NAMES = {
    "MGN9H": ("Linear rail", "Carriage"),
    "pulley": ("Motor pulley", "Grub screw", "Grub screw"),
    "Solenoid": ("Solenoid body", "Spring", "Bushing"),
}
_DIAMETERS: dict[str, float] = {
    "Extrusion2040_190mm": COMMON[end_tap]["d"],
    "Carriage": carriage_hole,
    "Nema17Motor": motor_hole,
    "Grub screw": set_screw_d,
    "Tip": m3_hole_dia,
}
_PITCH = {spec["d"]: spec["P"] for spec in COMMON.values()}


def _parts() -> list[tuple[str, str, CADShape]]:
    frame = Camera40Frame().build()
    # The driver fitting procedure works on an unmounted board. Carry just
    # the drivers into the mounted board's coordinate system.
    drivers = WI10Tmc2209().build()
    board = next(p for p in frame.leaves if p.label == "pcb")
    drivers.move(board.global_location)
    procedures = {step for step, _ in CAD_CHANNELS}
    groups: dict[tuple[str, str], deque[CADShape]] = defaultdict(deque)
    modules = [leaf for module in drivers.children[1:] for leaf in module.leaves]
    for part in (*frame.leaves, *modules):
        if part.label == "leads":
            continue  # Replaced by the animated harness.
        label = part.label
        if not label:
            parent = part.parent
            index = next(i for i, child in enumerate(parent.children) if child is part)
            label = _CHILD_NAMES[parent.label][index]
        step = next(
            (p.label for p in reversed(part.ancestors) if p.label in procedures), None
        )
        if step is None:
            raise ValueError(f"No animation procedure for {label}")
        groups[step, label].append(part)

    ordered = []
    for step, label in CAD_CHANNELS:
        if not groups[step, label]:
            raise ValueError(f"Missing CAD part {step}/{label}")
        ordered.append((step, label, groups[step, label].popleft()))
    for (step, label), unused in groups.items():
        if unused:
            raise ValueError(f"Unassigned CAD part {step}/{label}")
    return ordered


def _mesh(part: CADShape) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    # Bake the local shape once, then place each instance with its CAD transform.
    local = Compound.cast(part.wrapped.Located(Location().wrapped))
    vertices, faces = local.tessellate(0.03, 0.16)
    # OCCT returns one set of vertices per face. Weld the seams so that
    # bevels and screw threads can follow continuous edges in Blender.
    points = np.asarray([tuple(p) for p in vertices]).round(5)
    points, indices = np.unique(points, axis=0, return_inverse=True)
    triangles = indices.reshape(-1)[faces].astype(np.int32)
    a, b, c = triangles.T
    return points, triangles[(a != b) & (b != c) & (c != a)]


def thread_spec(label: str, points: NDArray[np.float64]) -> tuple[float, float]:
    """Major diameter and pitch in mm, from the same dimensions as the CAD."""
    if label.startswith(("Screw_", "TNut_")):
        size = label.rsplit("_", 1)[1].partition("x")[0]
        spec = COMMON[size]
        return spec["d"], spec["P"]
    if label == "Solenoid body":
        return 2 * bottom_rod_radius, groove_pitch
    diameter = _DIAMETERS.get(label)
    if label == "Nut":
        # Square and hex nuts share a CAD label. Measure their centred bore.
        diameter = round(2 * float(np.hypot(points[:, 0], points[:, 1]).min()), 2)
    if diameter is None:
        return 0, 0
    if diameter not in _PITCH:
        raise ValueError(f"Unknown thread diameter for {label}: {diameter} mm")
    return diameter, _PITCH[diameter]


def export(folder: Path) -> None:
    """Write one array archive with local geometry and installed poses."""
    # CAD uses -Y up and measures Z from the front edge of the long beams.
    bench = Location((0, -LONG_LENGTH / 2, body_height + EXT_THICKNESS), (-90, 0, 0))
    arrays: dict[str, Any] = {}
    parts = _parts()
    instances = []
    poses = []
    threads = []
    meshes: dict[tuple[str, bytes], int] = {}
    for i, (_, label, part) in enumerate(parts):
        points, faces = _mesh(part)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        points -= center
        threads.append(thread_spec(label, points))
        # Identical hardware shares a mesh even when it is repeated in
        # different procedures. Keep the instance pivots at the part centres.
        mesh = meshes.setdefault((label, points.tobytes()), i)
        if mesh == i:
            arrays[f"vertices{i}"] = points
            arrays[f"faces{i}"] = faces
        instances.append(mesh)
        pose = bench * part.global_location * Location(tuple(center))
        transform = pose.wrapped.Transformation()
        poses.append(
            [[transform.Value(r, c) for c in range(1, 5)] for r in range(1, 4)]
        )
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / "cad.npz",
        instances=instances,
        poses=poses,
        threads=threads,
        **arrays,
    )
