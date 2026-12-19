"""Save exact geometry and camera positions for retries within one build.

The solid BREP groups the drawings in camera order. Each drawing shares its
camera with the optional ghost layer so their projections align. The dispatcher
clears these checkpoints before a fresh build of the step.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import TypeGuard

from build123d import Compound, Vector, export_brep, import_brep

from hardware.port.filesystem import (
    atomic_output,
    is_link,
    is_nonempty_file,
    remove_path,
    sha256_file,
)

type CameraViews = dict[str, list[list[float]]]


def _valid_camera(camera: object) -> TypeGuard[list[list[float]]]:
    """Check that the saved view direction and up vector define a camera frame."""
    if not isinstance(camera, list) or len(camera) != 3:
        return False
    for vector in camera:
        if not isinstance(vector, list) or len(vector) != 3:
            return False
        if not all(type(v) in (int, float) and math.isfinite(v) for v in vector):
            return False
    position, up, target = map(Vector, camera)
    direction = position - target
    # Even finite coordinates can overflow when computing the view length.
    if not (0 < direction.length < math.inf and 0 < up.length < math.inf):
        return False
    # Parallel vectors can leave a tiny residual after normalization.
    return direction.normalized().cross(up.normalized()).length > 1e-12


def save(
    directory: Path,
    solid: Compound,
    ghost: Compound | None,
    views: CameraViews,
) -> None:
    """Write the manifest after the geometry files and their hashes are ready."""
    if is_link(directory):
        clear(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "checkpoint.json"
    manifest.unlink(missing_ok=True)
    layers = {}
    for name, shape in (("solid", solid), ("ghost", ghost)):
        if shape is None:
            continue
        path = directory / f"{name}.brep"
        with atomic_output(path) as tmp:
            if not export_brep(shape, tmp) or not is_nonempty_file(tmp):
                raise RuntimeError(f"Could not checkpoint render geometry: {path}")
        layers[name] = sha256_file(path)
    with atomic_output(manifest) as tmp:
        tmp.write_text(json.dumps({"layers": layers, "views": views}), encoding="utf-8")


def load(
    directory: Path, view_indices: Iterable[int]
) -> tuple[Compound, Compound | None, CameraViews] | None:
    """Load the geometry and views, or return None if the checkpoint is missing or invalid."""
    try:
        manifest = directory / "checkpoint.json"
        if is_link(directory) or not is_nonempty_file(manifest):
            return None
        data = json.loads(manifest.read_text(encoding="utf-8"))
        layers, raw_views = data["layers"], data["views"]
        if (
            not isinstance(layers, dict)
            or set(layers) not in ({"solid"}, {"solid", "ghost"})
            or not isinstance(raw_views, dict)
            or list(raw_views) != [str(i) for i in view_indices]
        ):
            return None
        views: CameraViews = {}
        for name, camera in raw_views.items():
            if not _valid_camera(camera):
                return None
            views[name] = camera
        for name, digest in layers.items():
            path = directory / f"{name}.brep"
            if not is_nonempty_file(path) or sha256_file(path) != digest:
                return None
        shapes = {}
        for name in layers:
            shape = import_brep(directory / f"{name}.brep")
            if not isinstance(shape, Compound):
                return None
            shapes[name] = shape
        drawings = shapes["solid"]
        if len(drawings) != len(views) or any(
            not isinstance(drawing, Compound) for drawing in drawings
        ):
            return None
        return drawings, shapes.get("ghost"), views
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None


def clear(directory: Path) -> None:
    remove_path(directory)
