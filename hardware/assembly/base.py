"""Export assembly steps as STEP models and render their selected views as SVG."""

import warnings
from pathlib import Path

from build123d import MM, Compound, ExportSVG, GeomType, LineType, ShapeList, Unit

from hardware.assembly import render_checkpoint
from hardware.assembly.projection import ISO, Camera, camera_view, drawing_geometry
from hardware.assembly.svg_utils import inject_non_scaling_strokes, strip_root_dims
from hardware.parts.base import BasePart
from hardware.port.filesystem import (
    atomic_output,
    is_nonempty_file,
    require_local_directory,
)
from hardware.scheme import (
    NAMED_VIEW_TAGS,
    RENDER_WORK_DIR,
    svg_path_for,
    validate_view_tag,
    variant_suffix,
)

# Top-level Compound labels recognised by BaseAssembly.render() for the
# two-layer split. The ``_layer_`` prefix namespaces them as render-routing
# tags so they can't collide with a normal part label like "solid" or
# "ghost" that a procedure might choose for an unrelated reason.
SOLID_LABEL = "_layer_solid"
GHOST_LABEL = "_layer_ghost"


# These shortcuts select cameras 0 and 1. A procedure with more cameras
# can use a literal tag such as ("exploded", 2) in its views list.
EXPLODED_CAM0 = NAMED_VIEW_TAGS["EXPLODED_CAM0"]
EXPLODED_CAM1 = NAMED_VIEW_TAGS["EXPLODED_CAM1"]
ASSEMBLED_CAM0 = NAMED_VIEW_TAGS["ASSEMBLED_CAM0"]
ASSEMBLED_CAM1 = NAMED_VIEW_TAGS["ASSEMBLED_CAM1"]


class BaseAssembly(BasePart[Compound]):
    """Build an assembled or exploded model and project its declared camera views.

    STEP filenames identify the procedure and variant. SVG filenames also
    include the camera index. For exploded drawings a procedure can label
    two top-level compounds SOLID_LABEL and GHOST_LABEL. The ghost layer
    shows the destination of a part with a lighter, dashed outline.
    """

    # Camera indices in SVG filenames refer to positions in this list.
    # A single Camera has index 0.
    camera: Camera | list[Camera] = ISO
    # With views=None, both variants render all cameras. Limiting
    # views saves exact HLR passes without changing STEP exports or
    # camera indices in filenames.
    views: list[tuple[str, int]] | None = None
    # SVG strokes keep a constant width as the drawing scales. A lighter
    # stroke distinguishes ghost positions from the solid geometry.
    line_weight: float = 0.8
    page_margin: float = 5 * MM
    ghost_line_weight: float = 0.4
    ghost_line_type: LineType = LineType.PHANTOM
    min_spline_length: float = 0.0

    def __init__(self, *, exploded: bool = False) -> None:
        super().__init__()
        self.exploded = exploded

    def name_suffix(self) -> str:
        """Identify the assembly variant in its STEP filename."""
        return variant_suffix(self.exploded)

    def bom_key(self) -> None:
        return None  # assemblies are structural; their parts register themselves

    def svg_path(self, index: int | None = None) -> Path:
        return svg_path_for(self._module_stem(), self.exploded, index=index)

    def _build(self) -> Compound:
        raise NotImplementedError

    @property
    def cameras(self) -> list[Camera]:
        """Camera list indexed by the camera number in each SVG filename."""
        return self.camera if isinstance(self.camera, list) else [self.camera]

    @property
    def view_indices(self) -> list[int]:
        """Return the camera indices to render for the current variant.

        With views set to None, use every camera. An explicit declaration may
        select no cameras for this variant. Unknown variants, duplicate tags,
        and out-of-range indices for this variant raise ValueError.
        """
        n = len(self.cameras)
        if self.views is None:
            return list(range(n))
        name = type(self).__name__
        try:
            tags = [validate_view_tag(tag) for tag in self.views]
        except ValueError as exc:
            raise ValueError(f"{name}.views: {exc}") from exc
        if len(set(tags)) != len(tags):
            raise ValueError(f"{name}.views has duplicate view tags")
        variant = "exploded" if self.exploded else "assembled"
        indices = [i for v, i in tags if v == variant]
        if bad := [i for i in indices if not 0 <= i < n]:
            raise ValueError(
                f"{name}.views: camera indices {bad} out of range for {n} camera(s)"
            )
        return indices

    def render(self, *, only_missing: bool = False) -> None:
        """Write one SVG per selected camera, using a shared projection for both layers.

        With ``only_missing``, reuse a valid geometry checkpoint and skip
        nonempty regular SVG files. Clear stale SVGs before the first attempt
        because retries do not verify their contents.
        """
        indices = self.view_indices
        if not indices:  # variant renders no views — skip the build
            return
        require_local_directory(RENDER_WORK_DIR)
        checkpoint = RENDER_WORK_DIR / f"{self._module_stem()}{self.name_suffix()}"
        resumed = render_checkpoint.load(checkpoint, indices) if only_missing else None
        if resumed is None:
            assembly = self.build()
            solid, ghost = _split_solid_ghost(assembly)
            cameras = self.cameras
            # A belt edge can outline a fold in one view and cross it in another.
            # Keep each camera's drawing in the same order in the checkpoint.
            drawings = Compound(drawing_geometry(solid, cameras[i]) for i in indices)
            views = {
                str(i): [list(v) for v in camera_view(assembly, cameras[i])]
                for i in indices
            }
            render_checkpoint.save(checkpoint, drawings, ghost, views)
        else:
            drawings, ghost, views = resumed

        with warnings.catch_warnings():
            # Hidden-line removal can leave a sub-micron ellipse at the edge of
            # a projected rim. Ignore only the warning for that invisible remnant.
            warnings.filterwarnings(
                "ignore", message="Skipping ellipse that is too small"
            )
            for i, drawing in zip(indices, drawings, strict=True):
                assert isinstance(drawing, Compound)
                path = self.svg_path(index=i)
                require_local_directory(path.parent)
                if only_missing and is_nonempty_file(path):
                    continue
                # Use the full assembly's target so both layers project in
                # the same direction even when their centers differ.
                cam_pos, up, look_at = views[str(i)]

                exporter = ExportSVG(unit=Unit.MM, margin=self.page_margin)
                exporter.add_layer(SOLID_LABEL, line_weight=self.line_weight)
                if ghost is not None:
                    exporter.add_layer(
                        GHOST_LABEL,
                        line_weight=self.ghost_line_weight,
                        line_type=self.ghost_line_type,
                    )

                solid_visible, _ = drawing.project_to_viewport(
                    cam_pos, up, look_at=look_at
                )
                if self.min_spline_length:
                    solid_visible = ShapeList(
                        edge
                        for edge in solid_visible
                        if edge.geom_type != GeomType.BSPLINE
                        or edge.length >= self.min_spline_length
                    )
                exporter.add_shape(solid_visible, layer=SOLID_LABEL)
                if ghost is not None:
                    ghost_visible, _ = ghost.project_to_viewport(
                        cam_pos, up, look_at=look_at
                    )
                    exporter.add_shape(ghost_visible, layer=GHOST_LABEL)

                with atomic_output(path) as tmp:
                    exporter.write(str(tmp))
                    if not is_nonempty_file(tmp):
                        raise RuntimeError(f"Could not render SVG: {path}")
                    tmp.write_text(
                        inject_non_scaling_strokes(
                            strip_root_dims(tmp.read_text(encoding="utf-8"))
                        ),
                        encoding="utf-8",
                    )
        render_checkpoint.clear(checkpoint)


def _split_solid_ghost(assembly: Compound) -> tuple[Compound, Compound | None]:
    """Return the solid geometry and optional ghost geometry for projection.

    Each reserved label may occur at most once among the top-level children.
    A missing solid label selects the entire assembly. An explicitly empty
    solid compound remains empty.
    """
    found: dict[str, Compound] = {}
    for child in getattr(assembly, "children", []):
        label = getattr(child, "label", None)
        if label not in (SOLID_LABEL, GHOST_LABEL):
            continue
        if label in found:
            raise ValueError(
                f"duplicate top-level {label!r} child in assembly "
                f"{assembly.label!r}; merge into one Compound"
            )
        found[label] = child
    solid = found.get(SOLID_LABEL, assembly)
    return solid, found.get(GHOST_LABEL)
