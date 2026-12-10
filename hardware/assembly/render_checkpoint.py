"""Save exact geometry and camera positions for retries within one build.

The BREP files preserve the solid and optional ghost layer. Both reuse the
camera computed from the full assembly so their projections align. The
dispatcher clears these checkpoints before a fresh build of the step.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Iterable
from pathlib import Path

from build123d import Compound, export_brep, import_brep


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(
    directory: Path,
    solid: Compound,
    ghost: Compound | None,
    views: dict[str, list[list[float]]],
) -> None:
    """Write the manifest after the geometry files and their hashes are ready."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "checkpoint.json"
    manifest.unlink(missing_ok=True)
    layers = {}
    for name, shape in (("solid", solid), ("ghost", ghost)):
        if shape is None:
            continue
        path = directory / f"{name}.brep"
        tmp = path.with_suffix(".tmp")
        if not export_brep(shape, tmp):
            raise RuntimeError(f"Could not checkpoint render geometry: {path}")
        tmp.replace(path)
        layers[name] = _digest(path)
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps({"layers": layers, "views": views}), encoding="utf-8")
    tmp.replace(manifest)


def load(
    directory: Path, view_indices: Iterable[int]
) -> tuple[Compound, Compound | None, dict[str, list[list[float]]]] | None:
    """Load the geometry and views, or return None if the checkpoint is missing or invalid."""
    try:
        data = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
        layers, views = data["layers"], data["views"]
        if (
            not isinstance(layers, dict)
            or set(layers) not in ({"solid"}, {"solid", "ghost"})
            or not isinstance(views, dict)
            or set(views) != {str(i) for i in view_indices}
        ):
            return None
        for camera in views.values():
            if len(camera) != 3 or any(
                len(vector) != 3 or not all(math.isfinite(value) for value in vector)
                for vector in camera
            ):
                return None
        for name, digest in layers.items():
            path = directory / f"{name}.brep"
            if path.is_symlink() or _digest(path) != digest:
                return None
        shapes = {name: import_brep(directory / f"{name}.brep") for name in layers}
        return shapes["solid"], shapes.get("ghost"), views
    except (OSError, ValueError, KeyError, TypeError):
        return None


def clear(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
