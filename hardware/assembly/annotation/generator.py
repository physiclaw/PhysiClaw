"""Generate manual highlights and callouts directly from procedure models.

Figure declarations in ``specs`` select the annotations to draw on each
raw SVG. Build the assembly only when a figure needs to be generated.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from hardware.assembly.annotation.callouts import draw_callouts
from hardware.assembly.annotation.features import highlight_regions
from hardware.assembly.annotation.geometry import Projection
from hardware.assembly.annotation.specs import figures_for
from hardware.assembly.annotation.svg import Drawing, compose, path_svg
from hardware.assembly.projection import camera_view
from hardware.port.filesystem import (
    atomic_output,
    is_nonempty_file,
    require_local_directory,
)
from hardware.scheme import ANNOTATION_DIR, SVG_DIR, annotation_filename

if TYPE_CHECKING:
    from hardware.assembly.base import BaseAssembly


def _write_figure(output: Path, result: str, intermediate: Path, paths: str) -> None:
    """Stage both files, then publish the final SVG as the completion marker."""
    with atomic_output(output) as figure_tmp, atomic_output(intermediate) as path_tmp:
        path_tmp.write_text(paths, encoding="utf-8")
        figure_tmp.write_text(result, encoding="utf-8")
        # Remove the old figure so a retry can detect an interrupted update.
        output.unlink(missing_ok=True)


def generate(assembly: BaseAssembly, *, only_missing: bool = False) -> list[Path]:
    """Write the declared annotations for a variant whose raw SVGs already exist.

    Return the paths of the final figures written. Each has a separate path-only
    SVG in the annotation directory. With ``only_missing``, skip a figure if both
    files are nonempty regular files. The raw render is left unchanged.
    """
    require_local_directory(SVG_DIR)
    require_local_directory(ANNOTATION_DIR)
    pending_figures = []
    for filename, figure in figures_for(
        assembly._module_stem(), assembly.exploded
    ).items():
        output = SVG_DIR / filename
        intermediate = ANNOTATION_DIR / annotation_filename(filename)
        if only_missing and is_nonempty_file(output) and is_nonempty_file(intermediate):
            continue
        pending_figures.append((figure, output, intermediate))
    if not pending_figures:
        return []

    visible_root = assembly.build()
    assembled_root = None
    written = []
    for figure, output, intermediate in pending_figures:
        camera_index = int(figure.view.rsplit("cam", 1)[1])
        projection = Projection(
            camera_view(visible_root, assembly.cameras[camera_index])
        )
        if (
            assembled_root is None
            and assembly.exploded
            and any(h.assembled for h in figure.highlights)
        ):
            assembled_root = type(assembly)(exploded=False).build()

        drawing = Drawing()
        for highlight, region in highlight_regions(
            figure.highlights,
            visible_root=visible_root,
            assembled_root=visible_root if assembled_root is None else assembled_root,
            projection=projection,
        ):
            drawing.region(region, highlight.color, highlight.opacity)
        if figure.callout:
            draw_callouts(
                figure.callout,
                root=visible_root,
                projection=projection,
                drawing=drawing,
            )

        original = (SVG_DIR / f"{figure.view}.svg").read_text(encoding="utf-8")
        paths = path_svg(original, drawing, figure.crop)
        result = compose(original, paths)
        _write_figure(output, result, intermediate, paths)
        written.append(output)
    return written
